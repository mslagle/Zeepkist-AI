import os
import sys
import json
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from zeep_env import ZeepkistEnv, LIDAR_MAX_DIST
from track_analyzer import TrackAnalyzer


class GhostDataset(Dataset):
    def __init__(self, obs_list, action_list, value_list):
        self.obs = torch.tensor(obs_list, dtype=torch.float32)
        self.actions = torch.tensor(action_list, dtype=torch.float32)
        self.values = torch.tensor(value_list, dtype=torch.float32)

    def __len__(self):
        return len(self.obs)

    def __getitem__(self, idx):
        return self.obs[idx], self.actions[idx], self.values[idx]


def extract_demonstrations(env, ghost_frames):
    env.ghost_frames = ghost_frames

    observations = []
    actions = []
    values = []

    n_frames = len(ghost_frames)
    print(f"Generating obstacle-aware & corridor recovery dataset from {n_frames} strategic racing line frames...")

    # Compute discounted return targets (gamma = 0.99) so the Critic (Value Network) is calibrated before RL starts
    gamma = 0.99
    step_rewards = np.zeros(n_frames, dtype=np.float32)
    for i in range(n_frames):
        # Expected per-step reward on the strategic line (~25 per new waypoint every ~5 physics steps + ~2.0 speed bonus)
        step_rewards[i] = 7.0
    step_rewards[-1] += 1000.0  # Terminal finish/checkpoint bonus

    returns = np.zeros(n_frames, dtype=np.float32)
    running_ret = 0.0
    for i in reversed(range(n_frames)):
        running_ret = step_rewards[i] + gamma * running_ret
        returns[i] = running_ret

    lateral_offsets = [-4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0]

    for i in range(n_frames - 1):
        f = ghost_frames[i]
        f_next = ghost_frames[i + 1]

        pos = np.array(f['p'], dtype=np.float32)
        next_pos = np.array(f_next['p'], dtype=np.float32)
        dt = 0.05
        delta_p = next_pos - pos
        delta_norm = float(np.linalg.norm(delta_p))
        speed_kph = float(f.get('s', 0.0))
        speed_ms = (speed_kph / 3.6) if speed_kph > 0.1 else (delta_norm / dt)
        vel_world = (delta_p / delta_norm) * speed_ms if delta_norm > 1e-4 else np.zeros(3, dtype=np.float32)

        quat = {'x': f['r'][0], 'y': f['r'][1], 'z': f['r'][2], 'w': f['r'][3]}

        qx, qy, qz, qw = quat['x'], quat['y'], quat['z'], quat['w']
        car_right = np.array([
            1.0 - 2.0 * (qy * qy + qz * qz),
            2.0 * (qx * qy + qw * qz),
            2.0 * (qx * qz - qw * qy)
        ], dtype=np.float32)

        brake_target = 1.0 if f.get('b', False) else 0.0
        arms_target = 1.0 if f.get('a', False) else 0.0
        base_val = float(returns[i])

        # 1. Standard Corridor Tracking & Recovery States (Clear 25m 9-beam SphereCast)
        for offset in lateral_offsets:
            perturbed_pos = pos + offset * car_right

            env.last_telemetry = {
                'Time': i * dt,
                'Position': {'x': float(perturbed_pos[0]), 'y': float(perturbed_pos[1]), 'z': float(perturbed_pos[2])},
                'Rotation': quat,
                'Velocity': {'x': float(vel_world[0]), 'y': float(vel_world[1]), 'z': float(vel_world[2])},
                'AngularVelocity': {'x': 0.0, 'y': 0.0, 'z': 0.0},
                'Speed': float(speed_ms),
                'IsSpawned': True,
                'IsSlipping': False,
                'IsGrounded': True,
                'SurfaceFriction': 1.0,
                'GroundNormal': {'x': 0.0, 'y': 1.0, 'z': 0.0},
                'CPDir': {'x': 0.0, 'y': 0.0, 'z': 1.0},
                'CPRelPos': {'x': 0.0, 'y': 0.0, 'z': 0.0},
                'LevelHash': 'BC_TRAIN',
                'ResetReason': 'None',
                'Lidar': [LIDAR_MAX_DIST] * 9,
                'SpawnCount': 1
            }
            env.last_ghost_index = i
            obs = env._get_obs()

            lh1_x, lh1_z = obs[23], max(1.0, obs[25])
            lh2_x, lh2_z = obs[26], max(1.0, obs[28])
            lh3_x, lh3_z = obs[29], max(1.0, obs[31])

            angle_near = np.arctan2(lh1_x, lh1_z)
            angle_mid = np.arctan2(lh2_x, lh2_z)
            angle_far = np.arctan2(lh3_x, lh3_z)

            blended_angle = angle_near * 0.72 + angle_mid * 0.20 + angle_far * 0.08
            # Tight high-precision lookahead cornering + clamped lateral recovery
            rel_x = float(obs[7])
            lat_corr = float(np.clip(rel_x * 0.28, -0.55, 0.55))
            steer_target = float(np.clip(blended_angle * 4.0 + lat_corr, -1.0, 1.0))

            observations.append(obs)
            actions.append([steer_target, brake_target, arms_target])
            values.append(base_val - abs(offset) * 15.0)

            # Explicit Anti-Slip recovery demo: if tires start slipping (obs[50]=1) at >70 km/h, gently relax steering
            if offset == 0.0 and speed_kph > 70.0 and abs(steer_target) > 0.20:
                obs_slip = obs.copy()
                obs_slip[50] = 1.0
                observations.append(obs_slip)
                actions.append([steer_target * 0.75, brake_target, arms_target])
                values.append(base_val - 20.0)

        # 2. Synthetic Obstacle Avoidance vs Side-Wall Discrimination
        # First: teach the Actor that outer side-wall guardrails (beams 0-1 or 7-8) when center is CLEAR
        # should NOT override the strategic racing line!
        env.last_telemetry['Position'] = {'x': float(pos[0]), 'y': float(pos[1]), 'z': float(pos[2])}
        env.last_ghost_index = i
        for side_lidar in (
            [3.0, 5.0, 12.0, LIDAR_MAX_DIST, LIDAR_MAX_DIST, LIDAR_MAX_DIST, LIDAR_MAX_DIST, LIDAR_MAX_DIST, LIDAR_MAX_DIST],
            [LIDAR_MAX_DIST, LIDAR_MAX_DIST, LIDAR_MAX_DIST, LIDAR_MAX_DIST, LIDAR_MAX_DIST, LIDAR_MAX_DIST, 12.0, 5.0, 3.0],
        ):
            env.last_telemetry['Lidar'] = side_lidar
            obs_wall = env._get_obs()
            lh1_x, lh1_z = obs_wall[23], max(1.0, obs_wall[25])
            lh2_x, lh2_z = obs_wall[26], max(1.0, obs_wall[28])
            lh3_x, lh3_z = obs_wall[29], max(1.0, obs_wall[31])
            blended_w = np.arctan2(lh1_x, lh1_z) * 0.72 + np.arctan2(lh2_x, lh2_z) * 0.20 + np.arctan2(lh3_x, lh3_z) * 0.08
            lat_w = float(np.clip(float(obs_wall[7]) * 0.28, -0.55, 0.55))
            steer_w = float(np.clip(blended_w * 4.0 + lat_w, -1.0, 1.0))
            observations.append(obs_wall)
            actions.append([steer_w, brake_target, arms_target])
            values.append(base_val)

        # Second: Emergency close-range obstacle dead ahead in center beams -> steer cleanly into open gap
        for obs_dist in (3.0, 5.5):
            lidar_left_blocked = [
                LIDAR_MAX_DIST, LIDAR_MAX_DIST, obs_dist + 2.0, obs_dist * 0.85, obs_dist * 0.9,
                LIDAR_MAX_DIST, LIDAR_MAX_DIST, LIDAR_MAX_DIST, LIDAR_MAX_DIST
            ]
            env.last_telemetry['Lidar'] = lidar_left_blocked
            obs_avoid_right = env._get_obs()
            gap_dir_right = float(obs_avoid_right[45])
            steer_avoid_right = float(np.clip(max(0.35, gap_dir_right * 1.1), -1.0, 1.0))
            observations.append(obs_avoid_right)
            actions.append([steer_avoid_right, brake_target, arms_target])
            values.append(base_val - 25.0)

            lidar_right_blocked = [
                LIDAR_MAX_DIST, LIDAR_MAX_DIST, LIDAR_MAX_DIST, LIDAR_MAX_DIST,
                obs_dist * 0.9, obs_dist * 0.85, obs_dist + 2.0, LIDAR_MAX_DIST, LIDAR_MAX_DIST
            ]
            env.last_telemetry['Lidar'] = lidar_right_blocked
            obs_avoid_left = env._get_obs()
            gap_dir_left = float(obs_avoid_left[45])
            steer_avoid_left = float(np.clip(min(-0.35, gap_dir_left * 1.1), -1.0, 1.0))
            observations.append(obs_avoid_left)
            actions.append([steer_avoid_left, brake_target, arms_target])
            values.append(base_val - 25.0)

    return (
        np.array(observations, dtype=np.float32),
        np.array(actions, dtype=np.float32),
        np.array(values, dtype=np.float32)
    )


def pretrain():
    import argparse
    parser = argparse.ArgumentParser(description="Zeepkist AI Behavioral Cloning Pretrainer")
    parser.add_argument("--fresh", action="store_true", help="Start fresh from scratch instead of fine-tuning existing weights")
    parser.add_argument("--epochs", type=int, default=None, help="Number of training epochs")
    args = parser.parse_args()

    print("=" * 65)
    print("Zeepkist AI - Strategic Race-Line & Obstacle-Aware Pretrainer")
    print("=" * 65)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    env = ZeepkistEnv()
    print("Connecting to mod on port 9092 to fetch active level ghost & corridor data...")
    env._send_input(0.0, 0.0, 0.0, request_ghost=True)

    connected = False
    for attempt in range(1, 7):
        if env._receive_points_from_mod(""):
            connected = True
            break

    if not connected or not env.ghost_frames:
        print("[FALLBACK] Checking cached strategy maps and saved runs for offline training data...")
        analyzer = TrackAnalyzer(script_dir=script_dir)
        runs_dir = os.path.join(script_dir, "runs")
        found_frames = None
        found_level = "EZ01"

        if os.path.exists(runs_dir):
            for level in os.listdir(runs_dir):
                level_dir = os.path.join(runs_dir, level)
                if os.path.isdir(level_dir):
                    files = [f for f in os.listdir(level_dir) if f.endswith('.json')]
                    if files:
                        # Sort by highest reward in filename so we pick the cleanest, furthest run
                        def _rew_key(fname):
                            try:
                                return int(fname.split("_rew")[1].split("_")[0])
                            except Exception:
                                return -999999

                        files.sort(key=_rew_key, reverse=True)
                        for fname in files[:50]:
                            with open(os.path.join(level_dir, fname), 'r', encoding='utf-8') as f:
                                data = json.load(f)
                                rframes = data.get('Frames', [])
                                if len(rframes) > 200 and float(rframes[0].get('s', 0.0)) < 2.0:
                                    # Trim any stationary stuck tail at the end of the run
                                    active_frames = [fr for fr in rframes if float(fr.get('s', 0.0)) >= 1.5]
                                    if len(active_frames) > 150:
                                        # Downsample 50Hz run frames by 5x to match ghost waypoint spacing (~10Hz)
                                        found_frames = [rframes[0]] + active_frames[::5]
                                        found_level = level
                                        print(
                                            f"Loaded {len(found_frames)} active baseline waypoints from top run: "
                                            f"{fname} (FurthestIdx={data.get('FurthestGhostIndex')}, Level={level})"
                                        )
                                        break
                        if found_frames:
                            break

        if found_frames:
            env.ghost_frames = analyzer.build_strategy(found_level, found_frames)
        else:
            print("[ERROR] Could not fetch ghost frames from mod or disk! Make sure Zeepkist is running on a track.")
            env.close()
            return

    ghost_frames = env.ghost_frames
    obs, actions, values = extract_demonstrations(env, ghost_frames)
    print(f"Generated {len(obs)} strategic state-action-value demonstrations (including obstacle-avoidance states).")

    env.close()
    time.sleep(0.3)

    dataset = GhostDataset(obs, actions, values)
    loader = DataLoader(dataset, batch_size=64, shuffle=True)

    venv = DummyVecEnv([lambda: ZeepkistEnv()])
    model_path = os.path.join(script_dir, "zeepkist_ai_model")

    norm_path = os.path.join(script_dir, "zeepkist_vec_normalize.pkl")
    if os.path.exists(norm_path):
        try:
            os.remove(norm_path)
        except Exception:
            pass

    if os.path.exists(model_path + ".zip"):
        backup_dir = os.path.join(script_dir, "backups")
        os.makedirs(backup_dir, exist_ok=True)
        backup_file = os.path.join(backup_dir, f"zeepkist_ai_model_backup_{int(time.time())}.zip")
        try:
            import shutil
            shutil.copy2(model_path + ".zip", backup_file)
            print(f"[BACKUP] Existing model archived to {backup_file}")
        except Exception:
            pass

    # Decoupled Actor (pi) and Critic (vf) architecture so value updates never corrupt steering weights
    policy_kwargs = dict(net_arch=dict(pi=[128, 128], vf=[256, 256]))

    model = None
    if not args.fresh and os.path.exists(model_path + ".zip"):
        try:
            print("[CONTINUAL LEARNING] Fine-tuning existing PPO model weights on strategic track demonstrations...")
            model = PPO.load(model_path, env=venv)
            epochs = args.epochs or 300
            lr = 3e-4
        except Exception as e:
            print(f"Observation space or architecture changed ({e}), initializing fresh decoupled PPO model.")
            model = None

    if model is None:
        print("[NEW MODEL] Initializing fresh decoupled PPO policy network (pi=[128,128], vf=[256,256])...")
        model = PPO(
            "MlpPolicy", venv, verbose=0,
            learning_rate=5e-5, gamma=0.99, gae_lambda=0.95, ent_coef=0.002,
            target_kl=0.015, policy_kwargs=policy_kwargs
        )
        epochs = args.epochs or 400
        lr = 8e-4

    policy = model.policy
    optimizer = optim.Adam(policy.parameters(), lr=lr)
    mse_loss = nn.MSELoss()

    print(f"\nTraining Decoupled Actor & Critic Networks ({epochs} epochs, lr={lr})...")
    for epoch in range(1, epochs + 1):
        total_act_loss = 0.0
        total_val_loss = 0.0
        for batch_obs, batch_act, batch_val in loader:
            batch_obs = batch_obs.to(model.device)
            batch_act = batch_act.to(model.device)
            batch_val = batch_val.to(model.device)

            optimizer.zero_grad()
            dist = policy.get_distribution(batch_obs)
            pred_act = dist.distribution.mean
            pred_val = policy.predict_values(batch_obs).squeeze(-1)

            act_loss = mse_loss(pred_act, batch_act)
            # Scale value loss so Critic calibrates simultaneously without dominating optimizer step
            val_loss = mse_loss(pred_val / 1000.0, batch_val / 1000.0)
            loss = act_loss + 0.25 * val_loss
            loss.backward()
            optimizer.step()

            total_act_loss += act_loss.item() * len(batch_obs)
            total_val_loss += val_loss.item() * len(batch_obs)

        avg_act = total_act_loss / len(dataset)
        avg_val = total_val_loss / len(dataset)
        if epoch % 50 == 0 or epoch == 1 or epoch == epochs:
            print(f"Epoch {epoch:3d}/{epochs} | Actor MSE: {avg_act:.6f} | Critic Scaled MSE: {avg_val:.6f}")

    # Set balanced initial exploration std (~0.22) so policy tracks lines cleanly while still exploring around obstacles
    with torch.no_grad():
        if hasattr(policy, 'log_std') and isinstance(policy.log_std, torch.nn.Parameter):
            policy.log_std.data.fill_(-1.5)

    model.save(model_path)
    venv.close()

    print(f"\n[SUCCESS] Pre-trained Actor + Critic PPO weights saved to {model_path}.zip!")
    print("You can now run 'start_training.bat' and your car will follow the Strategic Racing Line & dodge obstacles on Step 0!")


if __name__ == "__main__":
    pretrain()
