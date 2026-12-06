import gymnasium as gym
from gymnasium import spaces
import numpy as np
import socket
import json
import time
import os
import re
import struct
from track_analyzer import TrackAnalyzer

def append_training_log(msg):
    try:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        with open(os.path.join(script_dir, "zeepkist_training.log"), "a", encoding="utf-8") as f:
            f.write(msg + "\n")
            f.flush()
    except Exception:
        pass

def json_numpy_default(obj):
    if isinstance(obj, (np.integer, np.int64, np.int32, np.int16, np.int8)):
        return int(obj)
    if isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


LIDAR_ANGLES_DEG = np.array([-32.0, -20.0, -12.0, -5.0, 0.0, 5.0, 12.0, 20.0, 32.0], dtype=np.float32)
LIDAR_DIRS_NORM = LIDAR_ANGLES_DEG / 32.0
LIDAR_MAX_DIST = 25.0


class ZeepkistEnv(gym.Env):
    def __init__(self, telemetry_port=9090, input_port=9091, points_port=9092, host='127.0.0.1', use_curriculum=False, instance_id=None):
        super(ZeepkistEnv, self).__init__()

        if instance_id is not None:
            port_offset = instance_id * 10
            self.telemetry_port = 9090 + port_offset
            self.input_port = 9091 + port_offset
            self.points_port = 9092 + port_offset
        else:
            self.telemetry_port = telemetry_port
            self.input_port = input_port
            self.points_port = points_port

        self.instance_id = instance_id if instance_id is not None else 0
        self.host = host
        self.use_curriculum = use_curriculum

        # Action Space: [Steering (-1 to 1), Brake (0 to 1), ArmsUp (0 to 1)]
        self.action_space = spaces.Box(
            low=np.array([-1.0, 0.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32
        )

        # Observation space: 55 Continuous values
        # 0..6: Local dynamics (vel_local[3], ang_vel_local[3], speed[1])
        # 7..16: Strategic line target (rel_pos[3], rel_rot[4], target_speed[1], flags[2])
        # 17..22: Ground normal[3], track tangent dir[3]
        # 23..35: 4 multi-horizon lookaheads (12) + curvature_delta (1)
        # 36..44: 9-beam 25m surface-normal filtered SphereCast distances (9)
        # 45: safe_gap_offset (-1..1 best non-intercepting steering direction) (1)
        # 46..48: Corridor bounds [left_margin_norm, right_margin_norm, safe_offset_norm] (3)
        # 49..54: [last_steering, is_slipping, surface_friction, progress, has_ghost, is_grounded] (6)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(55,), dtype=np.float32)

        # Network setup
        self.telemetry_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self.telemetry_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        except Exception:
            pass
        self.telemetry_socket.bind((self.host, self.telemetry_port))
        self.telemetry_socket.settimeout(0.5)

        self.input_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

        self.last_telemetry = None
        self.current_level_hash = None
        self.ghost_frames = None  # Master Strategic Racing Line frames [{p, r, s, a, b, lc, rc, so}]
        self.alt_ghosts = []
        self.physics_paused = False

        script_dir = os.path.dirname(os.path.abspath(__file__))
        self.track_analyzer = TrackAnalyzer(script_dir=script_dir)

        self.last_ghost_index = 0
        self.max_ghost_index = 0
        self.global_max_ghost_index = 0
        self.steps_in_episode = 0
        self.stuck_start_time = None
        self.last_steering = 0.0
        self.episode_reward = 0.0
        self.last_log_time = time.time()
        self.live_hud_path = os.path.join(script_dir, "live_hud.json")
        self._last_hud_write = 0.0
        self.episode_start_unity_time = None
        self.episode_start_wall_time = time.time()
        self.author_time = 0.0
        self.track_tries = 0
        self._last_hud_track = None

        # Cumulative Time Tracking
        self.initial_unity_time = None
        self.current_unity_time = 0.0
        self.start_session_time = time.time()
        self.time_file = os.path.join(script_dir, "zeepkist_total_time.txt")
        self.accumulated_time = 0.0
        if os.path.exists(self.time_file):
            try:
                with open(self.time_file, "r") as f:
                    self.accumulated_time = float(f.read().strip())
                print(f"Loaded cumulative training time: {self.accumulated_time:.1f}s")
            except Exception:
                pass

        # Run Recording System (Stores all runs in same JSON schema as ghosts for replay & TrackAnalyzer)
        self.runs_dir = os.path.join(script_dir, "runs")
        os.makedirs(self.runs_dir, exist_ok=True)
        self.current_episode_frames = []

        if not os.path.exists("ghosts"):
            os.makedirs("ghosts")

    def set_physics_pause(self, paused: bool):
        """Freezes or unfreezes Unity FixedUpdate (Time.timeScale = 0f) during neural network updates."""
        self.physics_paused = bool(paused)
        for _ in range(3):
            self._send_input(self.last_steering, 0.0, 0.0, reset=False)
            time.sleep(0.005)

    def set_game_speed(self, speed: float):
        """Dynamically sets Unity Time.timeScale via UDP (e.g. 3.0x for fast search/RL, 1.0x for precision eval)."""
        self.game_speed = float(np.clip(speed, 0.5, 4.0))
        for _ in range(3):
            self._send_input(self.last_steering, 0.0, 0.0, reset=False)
            time.sleep(0.005)

    def get_run_metrics(self):
        """Returns current track progress metrics for Best-Weight Rollback Guard."""
        return {
            "max_ghost_index": int(self.max_ghost_index),
            "global_max_ghost_index": int(self.global_max_ghost_index)
        }

    def _receive_points_from_mod(self, expected_hash):
        print(f"Connecting to mod TCP server for ghost & corridor data ({expected_hash})...")
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.settimeout(12.0)
                s.connect((self.host, self.points_port))

                size_data = s.recv(4)
                if not size_data:
                    return False
                total_size = int.from_bytes(size_data, byteorder='little')

                chunks = []
                received = 0
                while received < total_size:
                    chunk = s.recv(min(total_size - received, 65536))
                    if not chunk:
                        break
                    chunks.append(chunk)
                    received += len(chunk)

                payload = b"".join(chunks).decode('utf-8')
                msg = json.loads(payload)

                recv_hash = msg.get("LevelHash")
                if expected_hash and recv_hash != expected_hash:
                    print(f"TCP Ghost hash mismatch: received {recv_hash}, expected {expected_hash}")
                    return False

                raw_frames = msg.get("Frames", [])
                self.alt_ghosts = msg.get("AltGhosts", [])
                try:
                    self.author_time = float(msg.get("AuthorTime", 0.0) or 0.0)
                except (ValueError, TypeError):
                    self.author_time = 0.0
                print(
                    f"Received {len(raw_frames)} primary corridor frames + "
                    f"{len(self.alt_ghosts)} alternate percentile ghosts (Level: {recv_hash})."
                )
                # Synthesize Master Strategic Racing Line from C# corridor + multi-ghosts + non-intercepting past runs
                self.ghost_frames = self.track_analyzer.build_strategy(
                    recv_hash or expected_hash, raw_frames, self.alt_ghosts
                )
                return True
        except Exception as e:
            print(f"TCP Ghost Error: {e}")
        return False

    def _receive_telemetry(self):
        try:
            data = None
            try:
                data, addr = self.telemetry_socket.recvfrom(8192)
                self.telemetry_socket.setblocking(False)
                while True:
                    try:
                        latest, _ = self.telemetry_socket.recvfrom(8192)
                        if latest:
                            data = latest
                    except (BlockingIOError, socket.error):
                        break
            finally:
                self.telemetry_socket.setblocking(True)
                self.telemetry_socket.settimeout(0.5)

            if not data:
                return False

            ptr = 0
            def read_float():
                nonlocal ptr
                val = struct.unpack('<f', data[ptr:ptr+4])[0]
                ptr += 4
                return float(val)
            def read_int():
                nonlocal ptr
                val = struct.unpack('<i', data[ptr:ptr+4])[0]
                ptr += 4
                return int(val)
            def read_bool():
                nonlocal ptr
                val = data[ptr] != 0
                ptr += 1
                return val
            def read_string():
                nonlocal ptr
                length = 0; shift = 0
                while True:
                    byte = data[ptr]; ptr += 1
                    length |= (byte & 0x7F) << shift
                    if (byte & 0x80) == 0:
                        break
                    shift += 7
                val = data[ptr:ptr+length].decode('utf-8')
                ptr += length
                return val

            t = {}
            t['Time'] = read_float()
            if self.initial_unity_time is None:
                self.initial_unity_time = t['Time']
            self.current_unity_time = t['Time']

            t['Position'] = {'x': read_float(), 'y': read_float(), 'z': read_float()}
            t['Rotation'] = {'x': read_float(), 'y': read_float(), 'z': read_float(), 'w': read_float()}
            t['Velocity'] = {'x': read_float(), 'y': read_float(), 'z': read_float()}
            t['AngularVelocity'] = {'x': read_float(), 'y': read_float(), 'z': read_float()}
            t['Speed'] = read_float()
            t['IsSpawned'] = read_bool()
            t['GhostLoaded'] = read_bool()
            t['GhostReady'] = read_bool()
            t['CheckpointReached'] = read_bool()

            t['IsSlipping'] = read_bool()
            t['IsGrounded'] = read_bool()
            t['SurfaceFriction'] = read_float()

            t['GroundNormal'] = {'x': read_float(), 'y': read_float(), 'z': read_float()}
            t['CPDir'] = {'x': read_float(), 'y': read_float(), 'z': read_float()}
            t['CPRelPos'] = {'x': read_float(), 'y': read_float(), 'z': read_float()}

            t['LevelHash'] = read_string()
            t['ResetReason'] = read_string()

            # Read 9-beam 25m SphereCast obstacle distances (with backward-compatible fallback)
            remaining = len(data) - ptr
            if remaining >= 9 * 4:
                t['Lidar'] = [read_float() for _ in range(9)]
                if len(data) - ptr >= 4:
                    t['SpawnCount'] = read_int()
                else:
                    t['SpawnCount'] = 0
            elif remaining >= 5 * 4:
                five_beams = [read_float() for _ in range(5)]
                # Interpolate 5 beams to 9 beams if old mod binary is running
                t['Lidar'] = list(np.interp(np.linspace(0, 4, 9), np.arange(5), five_beams))
                t['SpawnCount'] = 0
            else:
                t['Lidar'] = [LIDAR_MAX_DIST] * 9
                t['SpawnCount'] = 0

            self.last_telemetry = t

            if self.current_level_hash != t['LevelHash'] and t['LevelHash'] not in ("Unknown", "BC_TRAIN"):
                self.current_level_hash = t['LevelHash']
                self.ghost_frames = None
                self.global_max_ghost_index = 0

            return True
        except Exception:
            return False

    def _rotate_to_local(self, world_vec, quat):
        x, y, z, w = quat['x'], quat['y'], quat['z'], quat['w']
        q_vec = np.array([-x, -y, -z], dtype=np.float32)
        v = np.array(world_vec, dtype=np.float32)
        a = np.cross(q_vec, v) + w * v
        return v + 2.0 * np.cross(q_vec, a)

    def _relative_quaternion(self, q_car, q_ghost):
        ax, ay, az, aw = -q_car['x'], -q_car['y'], -q_car['z'], q_car['w']
        bx, by, bz, bw = q_ghost[0], q_ghost[1], q_ghost[2], q_ghost[3]
        x = aw * bx + ax * bw + ay * bz - az * by
        y = aw * by - ax * bz + ay * bw + az * bx
        z = aw * bz + ax * by - ay * bx + az * bw
        w = aw * bw - ax * bx - ay * by - az * bz
        return np.array([x, y, z, w], dtype=np.float32)

    @staticmethod
    def compute_safe_gap_offset(lidar_normalized, lookahead_near_local):
        """
        Determines the best non-intercepting steering direction in [-1.0, +1.0] from the 9-beam
        25m SphereCast array, favoring wide obstacle-free corridors aligned with the strategic lookahead.
        """
        d = np.clip(np.asarray(lidar_normalized, dtype=np.float32), 0.0, 1.0)
        if len(d) != 9:
            d = np.ones(9, dtype=np.float32)

        # Smooth across neighboring beams so the car steers into the center of wide openings
        kernel = np.array([0.22, 0.56, 0.22], dtype=np.float32)
        d_padded = np.pad(d, (1, 1), mode='edge')
        d_smooth = np.convolve(d_padded, kernel, mode='valid')

        desired_angle = np.arctan2(float(lookahead_near_local[0]), max(1.0, float(lookahead_near_local[2])))
        desired_norm = float(np.clip(desired_angle / np.radians(32.0), -1.0, 1.0))

        # If the path straight ahead (center 3 beams: -5, 0, +5 deg) is clear >18m, follow the strategic line directly
        if float(np.min(d[3:6])) > 0.72:
            return desired_norm

        # Obstacle ahead within 18m: prioritize non-intercepting range (d_smooth^2), tie-break by proximity to strategic lookahead
        scores = (d_smooth ** 2) - 0.25 * np.abs(LIDAR_DIRS_NORM - desired_norm)
        best_idx = int(np.argmax(scores))
        return float(LIDAR_DIRS_NORM[best_idx])

    def _get_obs(self):
        t = self.last_telemetry
        if not t or not t.get('IsSpawned', False):
            self.fallen_off = False
            self.veered_off = False
            return np.zeros(self.observation_space.shape[0], dtype=np.float32)

        car_pos = np.array([t['Position']['x'], t['Position']['y'], t['Position']['z']], dtype=np.float32)
        car_quat = t['Rotation']

        # 1. Local Dynamics
        vel_local = self._rotate_to_local([t['Velocity']['x'], t['Velocity']['y'], t['Velocity']['z']], car_quat)
        ang_vel_local = self._rotate_to_local([t['AngularVelocity']['x'], t['AngularVelocity']['y'], t['AngularVelocity']['z']], car_quat)

        # 2. Strategic Racing Line & Corridor Matching
        rel_ghost_pos = np.zeros(3, dtype=np.float32)
        rel_ghost_rot = np.array([0, 0, 0, 1], dtype=np.float32)
        ghost_speed = 0.0
        ghost_flags = [0.0, 0.0]
        corridor_info = [0.6, 0.6, 0.0]
        progress = 0.0

        self.fallen_off = False
        self.veered_off = False
        self.unannounced_respawn = False

        if self.ghost_frames:
            # Monotonic local search window [-2, +35] prevents index teleportation across loops or after crashes
            search_start = max(0, self.last_ghost_index - 2)
            search_end = min(len(self.ghost_frames), self.last_ghost_index + 35)
            subset = self.ghost_frames[search_start:search_end]

            if len(subset) > 0:
                pos_array = np.array([f['p'] for f in subset], dtype=np.float32)
                dists = np.sum((pos_array - car_pos) ** 2, axis=1)
                best_local = int(np.argmin(dists))
                self.last_ghost_index = search_start + best_local

            gf = self.ghost_frames[self.last_ghost_index]
            dist_to_line = float(np.linalg.norm(np.array(gf['p'], dtype=np.float32) - car_pos))

            # Unannounced Respawn Detection (only if car already drove >20m away from start and returned to grid)
            dist_to_start = float(np.linalg.norm(np.array(self.ghost_frames[0]['p'], dtype=np.float32) - car_pos))
            self.max_dist_from_start = max(getattr(self, 'max_dist_from_start', 0.0), dist_to_start)
            if (
                self.steps_in_episode > 40
                and self.max_dist_from_start > 20.0
                and dist_to_start < 4.0
                and float(t.get('Speed', 0.0)) < 2.5
            ):
                self.unannounced_respawn = True
                self.last_ghost_index = 0
                gf = self.ghost_frames[0]
                dist_to_line = dist_to_start

            # Failure Conditions: Only check veering after starting grid warmup (step > 30)
            if self.steps_in_episode > 30 and self.last_ghost_index > 3:
                self.veered_off = dist_to_line > 28.0
                self.fallen_off = (gf['p'][1] - car_pos[1]) > 25.0 or self.veered_off

            rel_ghost_pos = self._rotate_to_local(np.array(gf['p'], dtype=np.float32) - car_pos, car_quat)
            rel_ghost_rot = self._relative_quaternion(car_quat, gf['r'])
            ghost_speed = float(gf.get('s', 15.0))
            ghost_flags = [1.0 if gf.get('a', False) else 0.0, 1.0 if gf.get('b', False) else 0.0]

            # Corridor margins relative to car's current lateral position
            lc = float(gf.get('lc', -3.0))
            rc = float(gf.get('rc', 3.0))
            so = float(gf.get('so', 0.0))
            # rel_ghost_pos[0] is ghost_x in car frame => car lateral offset from ghost is -rel_ghost_pos[0]
            car_lat_from_line = -float(rel_ghost_pos[0])
            left_margin = np.clip((car_lat_from_line - lc) / 5.0, -1.0, 2.0)
            right_margin = np.clip((rc - car_lat_from_line) / 5.0, -1.0, 2.0)
            corridor_info = [float(left_margin), float(right_margin), float(so / 5.0)]

            # Multi-Horizon Lookaheads along Master Strategic Racing Line
            # Extrapolate past the final waypoint along the finish tangent so lookaheads never collapse at the finish gate!
            n_gf = len(self.ghost_frames)
            end_p = np.array(self.ghost_frames[-1]['p'], dtype=np.float32)
            prev_p = np.array(self.ghost_frames[max(0, n_gf - 4)]['p'], dtype=np.float32)
            end_vec = end_p - prev_p
            end_norm = float(np.linalg.norm(end_vec))
            end_dir = (end_vec / end_norm) if end_norm > 1e-3 else np.array([0.0, 0.0, 1.0], dtype=np.float32)
            avg_step_m = max(1.0, end_norm / float(max(1, min(3, n_gf - 1))))

            def _get_lookahead_world(offset_wps):
                idx = self.last_ghost_index + offset_wps
                if idx < n_gf:
                    return np.array(self.ghost_frames[idx]['p'], dtype=np.float32)
                overshoot = idx - (n_gf - 1)
                return end_p + end_dir * (overshoot * avg_step_m)

            lh1_world = _get_lookahead_world(10)
            lh2_world = _get_lookahead_world(25)
            lh3_world = _get_lookahead_world(55)
            lh4_world = _get_lookahead_world(95)

            lookahead1 = self._rotate_to_local(lh1_world - car_pos, car_quat)
            lookahead2 = self._rotate_to_local(lh2_world - car_pos, car_quat)
            lookahead3 = self._rotate_to_local(lh3_world - car_pos, car_quat)
            lookahead4 = self._rotate_to_local(lh4_world - car_pos, car_quat)

            curvature_delta = [float(lookahead3[0] - lookahead1[0])]

            tangent_world = lh1_world - np.array(gf['p'], dtype=np.float32)
            tangent_norm = np.linalg.norm(tangent_world)
            if tangent_norm > 1e-3:
                track_dir_world = tangent_world / tangent_norm
            else:
                track_dir_world = np.array([0.0, 0.0, 1.0], dtype=np.float32)
            track_dir_local = self._rotate_to_local(track_dir_world, car_quat)
            progress = self.last_ghost_index / float(len(self.ghost_frames))
        else:
            track_dir_local = self._rotate_to_local([t['CPDir']['x'], t['CPDir']['y'], t['CPDir']['z']], car_quat)
            lookahead1 = np.zeros(3, dtype=np.float32)
            lookahead2 = np.zeros(3, dtype=np.float32)
            lookahead3 = np.zeros(3, dtype=np.float32)
            lookahead4 = np.zeros(3, dtype=np.float32)
            curvature_delta = [0.0]

        # 3. Environment Sensors
        ground_normal_local = self._rotate_to_local([t['GroundNormal']['x'], t['GroundNormal']['y'], t['GroundNormal']['z']], car_quat)

        # 4. 9-Beam 25m Surface-Normal Filtered SphereCast Sensor (normalized 0.0 - 1.0)
        raw_lidar = t.get('Lidar', [LIDAR_MAX_DIST] * 9)
        if len(raw_lidar) == 5:
            raw_lidar = list(np.interp(np.linspace(0, 4, 9), np.arange(5), raw_lidar))
        lidar_normalized = np.clip(np.array(raw_lidar, dtype=np.float32) / LIDAR_MAX_DIST, 0.0, 1.0)
        # Filter concave ramp/crest self-hits where all 3 center beams uniformly hit the road surface <2.5m ahead
        c_beams = lidar_normalized[3:6]
        if float(np.max(c_beams)) < (2.5 / LIDAR_MAX_DIST) and float(np.max(c_beams) - np.min(c_beams)) < (1.0 / LIDAR_MAX_DIST):
            lidar_normalized = np.ones(9, dtype=np.float32)

        safe_gap_offset = self.compute_safe_gap_offset(lidar_normalized, lookahead1)

        obs = np.concatenate([
            vel_local, ang_vel_local, [t['Speed']],
            rel_ghost_pos, rel_ghost_rot, [ghost_speed], ghost_flags,
            ground_normal_local, track_dir_local,
            lookahead1, lookahead2, lookahead3, lookahead4, curvature_delta,
            lidar_normalized, [safe_gap_offset], corridor_info,
            [self.last_steering], [1.0 if t['IsSlipping'] else 0.0], [t['SurfaceFriction']],
            [progress], [1.0 if self.ghost_frames else 0.0],
            [1.0 if t['IsGrounded'] else 0.0]  # Index 54
        ]).astype(np.float32)

        return np.nan_to_num(obs)

    def _calculate_reward(self, obs, action):
        vel_local = obs[0:3]
        speed = float(obs[6])
        rel_ghost_pos = obs[7:10]
        target_ghost_speed = max(8.0, float(obs[14]))
        ghost_is_braking = obs[16] > 0.5
        track_dir_local = obs[20:23]
        lidar_norm = obs[36:45]
        safe_gap_offset = float(obs[45])
        left_margin_norm = float(obs[46])
        right_margin_norm = float(obs[47])
        is_grounded = obs[54] > 0.5

        # 0. TIME COST (Encourages fast lap completion)
        reward = -0.05

        # 1. CHECKPOINTS (+1,000)
        if self.last_telemetry.get('CheckpointReached', False):
            reward += 1000.0
            print(f"[REWARD] Checkpoint reached! +1000")

        # 2. MONOTONIC TRACK PROGRESS (+25 per new waypoint along Master Strategic Racing Line)
        if self.last_ghost_index > self.max_ghost_index:
            new_waypoints = min(15, self.last_ghost_index - self.max_ghost_index)
            reward += new_waypoints * 25.0
            self.max_ghost_index = self.last_ghost_index

        # 3. CORRIDOR-AWARE SPEED REWARD (No penalty for deviating from median line when inside safe corridor!)
        dist_to_path = float(np.linalg.norm(rel_ghost_pos))
        road_heading_alignment = max(0.0, float(track_dir_local[2]))
        inside_safe_corridor = (left_margin_norm > 0.05) and (right_margin_norm > 0.05)

        if inside_safe_corridor and dist_to_path < 3.5:
            # Full speed reward anywhere inside the verified obstacle-free corridor
            on_line_factor = road_heading_alignment
        else:
            on_line_factor = road_heading_alignment * float(np.exp(-max(0.0, dist_to_path - 1.5) * 0.35))

        speed_ratio = speed / target_ghost_speed
        if speed_ratio >= 1.0:
            speed_reward = 2.0 + (speed_ratio - 1.0) * 3.5
        else:
            speed_reward = speed_ratio * 2.0

        reward += speed_reward * on_line_factor

        # Penalize leaving the verified safe corridor bounds (capped so long runs never score worse than early crashes!)
        off_line_pen = 0.0
        if left_margin_norm < 0.0:
            off_line_pen += min(0.25, abs(left_margin_norm) * 0.25)
        if right_margin_norm < 0.0:
            off_line_pen += min(0.25, abs(right_margin_norm) * 0.25)
        if dist_to_path > 3.0:
            off_line_pen += min(0.35, (dist_to_path - 3.0) * 0.04)
        reward -= min(0.45, off_line_pen)

        # Final-approach finish-gate homing bonus (last 10% of track)
        progress = float(obs[52])
        if progress > 0.90 and dist_to_path < 5.0:
            reward += (1.0 - dist_to_path / 5.0) * road_heading_alignment * 3.0

        # 4. PROACTIVE OBSTACLE AVOIDANCE & NON-INTERCEPTING GAP ALIGNMENT
        steering = float(action[0])
        center_beams_min = float(np.min(lidar_norm[3:6]))  # Beams at -5, 0, +5 deg (out to 25m)
        overall_min_dist = float(np.min(lidar_norm)) * LIDAR_MAX_DIST

        if center_beams_min < 0.80 and progress < 0.96:
            # Obstacle detected within 20m dead ahead: strongly reward steering around it toward safe_gap_offset!
            urgency = 1.0 - (center_beams_min / 0.80)
            align_with_gap = 1.0 - abs(steering - safe_gap_offset)
            reward += urgency * align_with_gap * 3.0

        if overall_min_dist < 3.5 and progress < 0.96:
            reward -= min(0.50, (3.5 - overall_min_dist) * 0.15)

        # Hard obstacle impact detection (sudden speed loss > 3.5 m/s in 1 step without braking)
        prev_speed = getattr(self, 'prev_speed', speed)
        brake_input_chk = float(action[1])
        if self.steps_in_episode > 200 and brake_input_chk <= 0.30 and (prev_speed - speed) > 3.5:
            reward -= 200.0
        self.prev_speed = speed

        # 5. MOMENTUM CONSERVATION, ANTI-SLIP & SMOOTHNESS
        reward -= abs(steering) * (speed / 100.0) * 0.02
        steering_change = abs(steering - self.last_steering)
        reward -= (steering_change ** 2) * 0.08
        if float(obs[50]) > 0.5 and speed > 18.0:
            # Penalize high-speed tire slip (skidding scrubs 10-15 km/h of gravity momentum!)
            reward -= 1.5
        self.last_steering = steering

        # 6. BRAKING PENALTY
        brake_input = float(action[1])
        if brake_input > 0.01:
            if is_grounded and not ghost_is_braking and center_beams_min > 0.4:
                reward -= brake_input * 3.0
            else:
                reward -= brake_input * 0.05

        return float(reward)

    def _write_live_hud(self, steer=0.0, brake=0.0, arms=0.0, status="RACING", reason="None", force=False):
        if self.instance_id != 0:
            return
        now = time.time()
        if not force and (now - self._last_hud_write) < 0.50:
            return
        self._last_hud_write = now
        try:
            t = self.last_telemetry or {}
            unity_t = float(t.get("Time", 0.0) or 0.0)
            if self.episode_start_unity_time is not None and unity_t >= self.episode_start_unity_time:
                race_time = unity_t - self.episode_start_unity_time
            else:
                race_time = max(0.0, now - self.episode_start_wall_time)
            payload = {
                "updated_at": now,
                "track_uid": str(t.get("LevelHash", "Unknown")),
                "race_time": round(float(race_time), 3),
                "author_time": round(float(self.author_time), 3) if self.author_time > 0 else None,
                "speed": round(float(t.get("Speed", 0.0)), 1),
                "reward": round(float(self.episode_reward), 1),
                "steer": round(float(steer), 3),
                "brake": round(float(brake), 3),
                "arms": round(float(arms), 3),
                "is_spawned": bool(t.get("IsSpawned", False)),
                "status": status,
                "tries": int(self.track_tries),
                "last_reason": str(reason),
                "wp": int(self.last_ghost_index),
                "total_wps": int(len(self.ghost_frames)) if self.ghost_frames else 0,
                "source": "live_telemetry"
            }
            tmp_path = self.live_hud_path + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f)
            os.replace(tmp_path, self.live_hud_path)
        except Exception:
            pass

    def force_mod_reset(self):
        """Sends an immediate reset signal to the mod."""
        self._send_input(0.0, 0.0, 0.0, reset=True)

    def step(self, action):
        self.steps_in_episode += 1
        steering, brake, arms = float(action[0]), float(action[1]), float(action[2])

        # Deadzone for brake and arms so PPO Gaussian exploration noise around 0.0 never drags the brakes
        brake_cmd = brake if brake > 0.30 else 0.0
        arms_cmd = arms if arms > 0.30 else 0.0
        # High-speed Traction Control: gently relax steering only when tires actively break traction
        steer_cmd = steering
        if self.last_telemetry:
            cur_spd = float(self.last_telemetry.get('Speed', 0.0))
            if self.last_telemetry.get('IsSlipping', False) and cur_spd > 20.0:
                steer_cmd = steering * 0.55

        self._send_input(steer_cmd, brake_cmd, arms_cmd)

        if not self._receive_telemetry():
            self._telem_timeouts = getattr(self, "_telem_timeouts", 0) + 1
            if self._telem_timeouts >= 25:
                raise RuntimeError("Zeepkist telemetry stalled (process exited)")
            return self._get_obs(), 0.0, False, False, {}
        self._telem_timeouts = 0

        t = self.last_telemetry
        if t and t.get('IsSpawned', False):
            self.current_episode_frames.append({
                'p': [round(float(t['Position']['x']), 3), round(float(t['Position']['y']), 3), round(float(t['Position']['z']), 3)],
                'r': [round(float(t['Rotation']['x']), 4), round(float(t['Rotation']['y']), 4), round(float(t['Rotation']['z']), 4), round(float(t['Rotation']['w']), 4)],
                's': round(float(t['Speed']), 2),
                'a': round(float(arms), 2),
                'b': round(float(brake), 2),
                'steer': round(float(steering), 2)
            })

        obs = self._get_obs()

        # Check for immediate death / wheel loss / finish BEFORE adding any step reward!
        terminated = False
        termination_reason = "None"
        is_spawned = self.last_telemetry.get('IsSpawned', False)
        reset_reason = self.last_telemetry.get('ResetReason', 'None')
        if not is_spawned:
            self.unspawned_streak = getattr(self, 'unspawned_streak', 0) + 1
        else:
            self.unspawned_streak = 0

        if not is_spawned and self.steps_in_episode > 10 and (reset_reason not in ("None", "") or self.unspawned_streak >= 25):
            termination_reason = reset_reason if reset_reason not in ("None", "") else "Unspawned"
            if termination_reason == "Finished":
                expected_steps = len(self.ghost_frames) * 7.5 if self.ghost_frames else 6000.0
                time_bonus = max(0.0, (expected_steps - self.steps_in_episode) * 8.0)
                reward = 10000.0 + time_bonus
            elif termination_reason == "Wheel Broken" or termination_reason.startswith("Crashed"):
                reward = -2000.0
            else:
                reward = -150.0
            self.episode_reward += reward
            msg = f"[RESET] Reason: {termination_reason} | Final Reward: {self.episode_reward:.2f}"
            print(msg)
            append_training_log(msg)
            terminated = True
        elif not is_spawned:
            # Brief 1-frame unspawned packet with Reason=None: hold reward at 0 without falsely killing the run
            reward = 0.0
        else:
            reward = self._calculate_reward(obs, action)
            self.episode_reward += reward

        if self.last_ghost_index > self.global_max_ghost_index:
            self.global_max_ghost_index = self.last_ghost_index

        if self.episode_start_unity_time is None and self.last_telemetry and self.last_telemetry.get('IsSpawned', False):
            self.episode_start_unity_time = float(self.last_telemetry.get('Time', 0.0) or 0.0)
            self.episode_start_wall_time = time.time()

        hud_status = "PAUSED" if getattr(self, "physics_paused", False) else ("FINISHED" if termination_reason == "Finished" else ("CRASHED" if terminated else "RACING"))
        self._write_live_hud(steer_cmd, brake_cmd, arms_cmd, status=hud_status, reason=termination_reason, force=terminated)

        # Stuck / Slow Crawl Detection (after 3-2-1 countdown + initial rollout: steps > 200)
        speed = float(obs[6])
        if not terminated and self.steps_in_episode > 200 and speed < 2.5:
            if self.stuck_start_time is None:
                self.stuck_start_time = time.time()
            elif time.time() - self.stuck_start_time > 6.0:
                termination_reason = "Stuck (Speed < 2.5 for 6s)"
                reward -= 150.0
                self.episode_reward -= 150.0
                msg = f"[RESET] Reason: {termination_reason} | Final Reward: {self.episode_reward:.2f}"
                print(msg)
                append_training_log(msg)
                terminated = True
        else:
            self.stuck_start_time = None

        now = time.time()
        if now - self.last_log_time > 30.0:
            session_delta = 0.0
            if self.initial_unity_time is not None:
                session_delta = self.current_unity_time - self.initial_unity_time
            total_time = self.accumulated_time + session_delta
            msg = f"[STATUS] Time: {int(total_time)}s | Ep Steps: {self.steps_in_episode} | Ep Reward: {self.episode_reward:.2f}"
            print(msg)
            append_training_log(msg)
            self.last_log_time = now

        if not terminated:
            if getattr(self, 'unannounced_respawn', False):
                termination_reason = "Respawned / Reset"
                msg = f"[RESET] Reason: {termination_reason} | Final Reward: {self.episode_reward:.2f}"
                print(msg)
                append_training_log(msg)
                terminated = True
            elif getattr(self, 'fallen_off', False):
                termination_reason = "Veered off track (>16m from line)" if getattr(self, 'veered_off', False) else "Fell off track (>15m below line)"
                reward -= 150.0
                self.episode_reward -= 150.0
                msg = f"[RESET] Reason: {termination_reason} | Final Reward: {self.episode_reward:.2f}"
                print(msg)
                append_training_log(msg)
                terminated = True

            if self.steps_in_episode > 15000:
                termination_reason = "Step Limit Reached"
                msg = f"[RESET] Reason: {termination_reason} | Final Reward: {self.episode_reward:.2f}"
                print(msg)
                append_training_log(msg)
                terminated = True

        info = {"max_ghost_index": int(self.max_ghost_index), "termination_reason": termination_reason}
        if terminated:
            # Update Master Strategic Racing Line if this episode found a faster non-intercepting segment line
            try:
                self.track_analyzer.update_from_episode(
                    self.current_episode_frames, self.max_ghost_index, termination_reason
                )
            except Exception:
                pass
            self._save_episode_run(termination_reason)

        return obs, reward, terminated, False, info

    def _save_episode_run(self, reason):
        """Saves completed episode trajectory in standard ghost JSON format for replay & TrackAnalyzer."""
        if not self.current_episode_frames or len(self.current_episode_frames) < 15:
            self.current_episode_frames = []
            return

        level_hash = self.current_level_hash or "UnknownLevel"
        track_runs_dir = os.path.join(self.runs_dir, level_hash)
        os.makedirs(track_runs_dir, exist_ok=True)

        timestamp = int(time.time())
        safe_reason = re.sub(r'[^a-zA-Z0-9_-]', '_', reason)[:20]
        filename = f"run_{timestamp}_inst{self.instance_id}_rew{int(self.episode_reward)}_{safe_reason}.json"
        filepath = os.path.join(track_runs_dir, filename)

        data = {
            "LevelHash": str(level_hash),
            "FrameCount": int(len(self.current_episode_frames)),
            "EpisodeReward": round(float(self.episode_reward), 2),
            "EpisodeSteps": int(self.steps_in_episode),
            "TerminationReason": str(reason),
            "FurthestGhostIndex": int(self.max_ghost_index),
            "Frames": self.current_episode_frames
        }

        try:
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(data, f, default=json_numpy_default)
        except Exception as e:
            print(f"Error saving run recording: {e}")

        self.current_episode_frames = []

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.steps_in_episode = 0
        self.physics_paused = False

        spawn_index = -1
        self.last_ghost_index = 0
        self.max_ghost_index = 0
        self.max_dist_from_start = 0.0
        self.prev_speed = 0.0
        self.unspawned_streak = 0
        self.last_steering = 0.0
        self.episode_reward = 0.0
        self.stuck_start_time = None
        self.episode_start_unity_time = None
        self.episode_start_wall_time = time.time()
        cur_lvl = str(self.last_telemetry.get("LevelHash", "")) if self.last_telemetry else ""
        if cur_lvl and cur_lvl != self._last_hud_track:
            self._last_hud_track = cur_lvl
            self.track_tries = 1
        else:
            self.track_tries += 1
        self.current_episode_frames = []

        pre_spawn_count = self.last_telemetry.get('SpawnCount', 0) if self.last_telemetry else 0

        print(f"\n--- NEW RACE STARTING (Starting Grid | Furthest: {self.global_max_ghost_index}) ---")
        self._send_input(0.0, 0.0, 0.0, reset=True, spawn_index=spawn_index)

        # 1. Initial startup: wait for car to spawn and load ghost + strategy data
        if self.last_telemetry is None or self.ghost_frames is None:
            self.telemetry_socket.settimeout(0.5)
            start_wait_true = time.time()
            while time.time() - start_wait_true < 30.0:
                try:
                    if self._receive_telemetry():
                        if self.last_telemetry.get('IsSpawned', False):
                            level = self.last_telemetry['LevelHash']
                            if self.ghost_frames is None:
                                self._send_input(0.0, 0.0, 0.0, request_ghost=True)
                                if self._receive_points_from_mod(level):
                                    break
                            else:
                                break
                    time.sleep(0.02)
                except KeyboardInterrupt:
                    print("\nReset interrupted by user.")
                    raise
            else:
                print("Reset timed out after 30 seconds. Car may not be spawned.")
        else:
            # 2. Verified Respawn Handshake: wait for Unity to confirm respawn at starting grid!
            # Prevents dropped UDP resets and eliminates phantom +6,000 waypoint rewards.
            start_pos = np.array(self.ghost_frames[0]['p'], dtype=np.float32)
            wait_start = time.time()
            last_retry = wait_start
            while time.time() - wait_start < 5.0:
                if self._receive_telemetry():
                    t = self.last_telemetry
                    if t.get('IsSpawned', False):
                        cur_spawn_count = t.get('SpawnCount', 0)
                        car_pos = np.array([t['Position']['x'], t['Position']['y'], t['Position']['z']], dtype=np.float32)
                        dist_to_grid = float(np.linalg.norm(car_pos - start_pos))
                        if (cur_spawn_count > pre_spawn_count) or (dist_to_grid < 5.0 and t.get('Speed', 0.0) < 2.0):
                            break
                # Only re-send latched reset if Unity hasn't processed it after 0.4s
                if time.time() - last_retry > 0.40:
                    self._send_input(0.0, 0.0, 0.0, reset=True, spawn_index=spawn_index)
                    last_retry = time.time()
                time.sleep(0.01)

        # Flush socket so step 1 gets fresh post-spawn telemetry
        self.telemetry_socket.settimeout(0.0)
        try:
            while True:
                self.telemetry_socket.recv(8192)
        except Exception:
            pass
        self.telemetry_socket.settimeout(0.5)

        self._receive_telemetry()
        return self._get_obs(), {}

    def save_time(self):
        """Persists total cumulative training time to disk."""
        if self.instance_id == 0:
            session_delta = max(0.0, time.time() - self.start_session_time)
            total = self.accumulated_time + session_delta
            try:
                with open(self.time_file, "w") as f:
                    f.write(f"{total:.1f}")
            except Exception as e:
                print(f"Error saving time file: {e}")

    def close(self):
        try:
            self.set_physics_pause(False)
        except Exception:
            pass
        self.save_time()
        self.telemetry_socket.close()
        self.input_socket.close()

    def _send_input(self, steering, brake, arms, reset=False, request_ghost=False, spawn_index=-1):
        header = struct.pack('<fffBBi', float(steering), float(brake), float(arms), 1 if reset else 0, 1 if request_ghost else 0, int(spawn_index))

        session_delta = 0.0
        if self.initial_unity_time is not None:
            session_delta = self.current_unity_time - self.initial_unity_time

        total_time = self.accumulated_time + session_delta

        # Send visual target markers (4 lookaheads along Master Strategic Racing Line)
        target_pts = [[0, 0, 0]] * 4
        if self.ghost_frames and len(self.ghost_frames) > 0:
            idxs = [
                min(len(self.ghost_frames) - 1, self.last_ghost_index + 10),
                min(len(self.ghost_frames) - 1, self.last_ghost_index + 25),
                min(len(self.ghost_frames) - 1, self.last_ghost_index + 55),
                min(len(self.ghost_frames) - 1, self.last_ghost_index + 95),
            ]
            target_pts = [self.ghost_frames[i]['p'] for i in idxs]

        input_data = {
            "p": target_pts,
            "t": round(float(total_time), 1),
            "rew": round(float(self.episode_reward), 1),
            "pause": bool(self.physics_paused),
            "speed": round(float(getattr(self, "game_speed", 3.0)), 2)
        }
        msg = header + json.dumps(input_data, default=json_numpy_default).encode('utf-8')
        try:
            self.input_socket.sendto(msg, (self.host, self.input_port))
        except Exception:
            pass
