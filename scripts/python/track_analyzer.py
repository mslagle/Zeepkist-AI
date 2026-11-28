import os
import glob
import json
import time
import numpy as np


class TrackAnalyzer:
    """
    Dual-Layer Track & Race-Line Mapper:
      1. Ingests Unity C# Pre-Race Corridor & Obstacle Sweep bounds (lc, rc, so) per waypoint.
      2. Filters multi-percentile GTR ghosts + historical AI runs in runs/<LevelHash>/ strictly
         for trajectory segments that did NOT intercept any obstacle (survived segment k and k+1).
      3. Ranks all surviving non-intercepting trajectories per segment by fastest traversal time
         and highest exit velocity, stitching them into a Master Strategic Racing Line.
      4. Continuously updates the Master Strategic Racing Line online whenever an episode discovers
         a faster non-intercepting trajectory through a segment.
    """

    def __init__(self, script_dir=None, segment_length=15):
        if script_dir is None:
            script_dir = os.path.dirname(os.path.abspath(__file__))
        self.script_dir = script_dir
        self.runs_dir = os.path.join(script_dir, "runs")
        self.cache_dir = os.path.join(script_dir, "ghosts")
        os.makedirs(self.cache_dir, exist_ok=True)
        self.segment_length = segment_length

        self.level_hash = None
        self.base_frames = None
        self.master_frames = None
        self.segment_best_scores = {}
        self.tangents = None
        self.rights = None
        self.ups = None

    @staticmethod
    def _quat_to_axes(q):
        """Returns (right, up, forward) unit vectors in world space from Unity quaternion [x, y, z, w]."""
        x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
        right = np.array([
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y + w * z),
            2.0 * (x * z - w * y)
        ], dtype=np.float32)
        up = np.array([
            2.0 * (x * y - w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z + w * x)
        ], dtype=np.float32)
        forward = np.array([
            2.0 * (x * z + w * y),
            2.0 * (y * z - w * x),
            1.0 - 2.0 * (x * x + y * y)
        ], dtype=np.float32)
        return right, up, forward

    def _compute_reference_basis(self, frames):
        n = len(frames)
        positions = np.array([f['p'] for f in frames], dtype=np.float32)
        tangents = np.zeros((n, 3), dtype=np.float32)
        rights = np.zeros((n, 3), dtype=np.float32)
        ups = np.zeros((n, 3), dtype=np.float32)

        for i in range(n):
            nxt = min(n - 1, i + 1)
            prv = max(0, i - 1)
            r_vec, u_vec, f_vec = self._quat_to_axes(frames[i]['r'])
            diff = positions[nxt] - positions[prv]
            norm = np.linalg.norm(diff)
            t_vec = (diff / norm) if norm > 1e-4 else f_vec
            right_cross = np.cross(u_vec, t_vec)
            r_norm = np.linalg.norm(right_cross)
            if r_norm > 1e-4:
                r_vec = right_cross / r_norm
            tangents[i] = t_vec
            rights[i] = r_vec
            ups[i] = u_vec

        self.tangents = tangents
        self.rights = rights
        self.ups = ups
        return positions, tangents, rights, ups

    def _map_trajectory_to_waypoints(self, traj_frames, ref_positions):
        """
        Maps a sequence of trajectory frames onto the reference waypoint indices [0 .. N-1]
        monotonically, returning (mapped_frame_indices, valid_mask).
        """
        n_ref = len(ref_positions)
        if not traj_frames or len(traj_frames) < 5:
            return None

        traj_pos = np.array([f['p'] for f in traj_frames], dtype=np.float32)
        # Verify trajectory starts near the reference start (or within valid corridor)
        # Reject corrupted unlatched-reset runs that started mid-track
        start_dist = float(np.linalg.norm(traj_pos[0] - ref_positions[0]))
        if start_dist > 12.0:
            return None

        # Assign each trajectory point to its closest monotonic reference waypoint
        ref_to_traj = {}
        cur_ref = 0
        for t_idx in range(len(traj_pos)):
            win_end = min(n_ref, cur_ref + 25)
            dists = np.sum((ref_positions[cur_ref:win_end] - traj_pos[t_idx]) ** 2, axis=1)
            best_offset = int(np.argmin(dists))
            if dists[best_offset] <= 144.0:  # Within 12m of reference spline
                cur_ref = cur_ref + best_offset
                if cur_ref not in ref_to_traj:
                    ref_to_traj[cur_ref] = t_idx

        return ref_to_traj

    @staticmethod
    def _resample_frames(frames, target_dt=0.055):
        """Resamples a ghost trajectory to uniform target_dt (55ms) so lookahead horizons are consistent across all tracks."""
        if not frames or len(frames) < 5:
            return frames
        times = np.array([float(f.get('t', i * target_dt)) for i, f in enumerate(frames)], dtype=np.float64)
        # Ensure strictly increasing times
        if times[-1] <= 0.5 or np.any(np.diff(times) < 0):
            return frames
        avg_dt = (times[-1] - times[0]) / max(1, len(frames) - 1)
        # Skip resampling if already close to 55ms (within 20%)
        if 0.044 <= avg_dt <= 0.066:
            return frames
        t_new = np.arange(times[0], times[-1] + 1e-6, target_dt)
        if len(t_new) < 5:
            return frames
        pos = np.array([f['p'] for f in frames], dtype=np.float64)
        rot = np.array([f['r'] for f in frames], dtype=np.float64)
        spd = np.array([float(f.get('s', 15.0)) for f in frames], dtype=np.float64)
        lc = np.array([float(f.get('lc', -3.0)) for f in frames], dtype=np.float64)
        rc = np.array([float(f.get('rc', 3.0)) for f in frames], dtype=np.float64)
        arms = np.array([1.0 if (f.get('a', False) if isinstance(f.get('a'), bool) else float(f.get('a', 0.0)) > 0.5) else 0.0 for f in frames])
        brk = np.array([1.0 if (f.get('b', False) if isinstance(f.get('b'), bool) else float(f.get('b', 0.0)) > 0.5) else 0.0 for f in frames])

        # Align quaternion signs for smooth linear interpolation
        for i in range(1, len(rot)):
            if np.dot(rot[i - 1], rot[i]) < 0:
                rot[i] = -rot[i]

        resampled = []
        for tv in t_new:
            idx = int(np.searchsorted(times, tv, side='right')) - 1
            idx = max(0, min(len(frames) - 2, idx))
            t0, t1 = times[idx], times[idx + 1]
            alpha = float(np.clip((tv - t0) / max(1e-6, t1 - t0), 0.0, 1.0))
            p_i = (1.0 - alpha) * pos[idx] + alpha * pos[idx + 1]
            r_i = (1.0 - alpha) * rot[idx] + alpha * rot[idx + 1]
            rn = np.linalg.norm(r_i)
            if rn > 1e-6:
                r_i = r_i / rn
            s_i = (1.0 - alpha) * spd[idx] + alpha * spd[idx + 1]
            lc_i = (1.0 - alpha) * lc[idx] + alpha * lc[idx + 1]
            rc_i = (1.0 - alpha) * rc[idx] + alpha * rc[idx + 1]
            near = idx if alpha < 0.5 else idx + 1
            resampled.append({
                'p': [float(p_i[0]), float(p_i[1]), float(p_i[2])],
                'r': [float(r_i[0]), float(r_i[1]), float(r_i[2]), float(r_i[3])],
                's': float(s_i),
                'a': bool(arms[near] > 0.5),
                'b': bool(brk[near] > 0.5),
                't': float(tv),
                'lc': float(lc_i),
                'rc': float(rc_i),
                'so': 0.0,
            })
        return resampled

    def build_strategy(self, level_hash, primary_frames, alt_ghosts=None, max_runs_to_scan=400):
        """
        Synthesizes the Master Strategic Racing Line and obstacle-free corridor bounds
        by combining Unity C# corridor sweep data + multi-percentile GTR ghosts +
        non-intercepting historical run trajectories.
        """
        self.level_hash = level_hash or "UnknownLevel"
        if not primary_frames or len(primary_frames) < 5:
            return primary_frames

        # Allow explicit ghost selection via ZEEP_GHOST_CHOICE env var (auto, primary, alt0, alt1, alt2, alt3)
        choice = os.environ.get("ZEEP_GHOST_CHOICE", "auto").strip().lower()
        selected_base = primary_frames
        if choice == "primary":
            selected_base = primary_frames
        elif choice.startswith("alt") and alt_ghosts:
            try:
                ai = int(choice[3:])
                if 0 <= ai < len(alt_ghosts) and alt_ghosts[ai] and len(alt_ghosts[ai]) > 10:
                    selected_base = alt_ghosts[ai]
            except Exception:
                pass
        else:
            # Prefer the fast, safe 30th-percentile GTR ghost (alt_ghosts[1]) as the continuous base spline when faster than median
            if alt_ghosts and len(alt_ghosts) >= 2 and alt_ghosts[1] and len(alt_ghosts[1]) > 10:
                try:
                    if float(alt_ghosts[1][-1].get('t', 9999.0)) < float(primary_frames[-1].get('t', 9999.0)):
                        selected_base = alt_ghosts[1]
                except Exception:
                    pass

        selected_base = self._resample_frames(selected_base, target_dt=0.055)

        # Normalize frame fields so lc, rc, so always exist
        normalized_base = []
        for idx, f in enumerate(selected_base):
            nf = dict(f)
            nf['p'] = [float(x) for x in f['p']]
            nf['r'] = [float(x) for x in f['r']]
            nf['s'] = float(f.get('s', 15.0))
            nf['a'] = bool(f.get('a', False)) if isinstance(f.get('a'), bool) else float(f.get('a', 0.0)) > 0.5
            nf['b'] = bool(f.get('b', False)) if isinstance(f.get('b'), bool) else float(f.get('b', 0.0)) > 0.5
            nf['t'] = float(f.get('t', idx * 0.1))
            nf['lc'] = float(f.get('lc', -3.0))
            nf['rc'] = float(f.get('rc', 3.0))
            nf['so'] = 0.0
            normalized_base.append(nf)

        self.base_frames = normalized_base
        n_waypoints = len(normalized_base)
        ref_pos, tangents, rights, ups = self._compute_reference_basis(normalized_base)

        # Keep continuous single-ghost spline intact (multi-ghost segment splicing causes micro-kinks and undoes safe-ghost selection)
        candidates = [(normalized_base, n_waypoints - 1, True)]

        # 3. Historical AI runs from scripts/python/runs/<LevelHash>/
        track_runs_dir = os.path.join(self.runs_dir, self.level_hash)
        if os.path.exists(track_runs_dir):
            run_files = glob.glob(os.path.join(track_runs_dir, "*.json"))
            if run_files:
                # Prioritize highest-reward and most recent runs
                def _run_sort_key(path):
                    base = os.path.basename(path)
                    try:
                        rew_part = base.split("_rew")[1].split("_")[0]
                        return int(rew_part)
                    except Exception:
                        return 0

                run_files.sort(key=_run_sort_key, reverse=True)
                selected_files = run_files[:max_runs_to_scan]

                for rf in selected_files:
                    try:
                        with open(rf, "r", encoding="utf-8") as fp:
                            rdata = json.load(fp)
                        rframes = rdata.get("Frames", [])
                        if len(rframes) < 35:
                            continue
                        reason = str(rdata.get("TerminationReason", ""))
                        furthest = int(rdata.get("FurthestGhostIndex", 0))
                        # Reject runs that started mid-track due to old unlatched reset bug
                        p0 = np.array(rframes[0]['p'], dtype=np.float32)
                        if float(np.linalg.norm(p0 - ref_pos[0])) > 12.0:
                            continue

                        if reason == "Finished":
                            safe_limit = n_waypoints - 1
                        else:
                            # Non-intercepting survival margin: only trust segments at least 20 waypoints
                            # BEFORE the point where the car intercepted an obstacle / broke a wheel / got stuck
                            safe_limit = furthest - 20

                        if safe_limit >= self.segment_length:
                            candidates.append((rframes, safe_limit, False))
                    except Exception:
                        continue

        # Map all valid candidates to reference waypoints
        mapped_candidates = []
        for c_frames, safe_limit, is_ghost in candidates:
            mapping = self._map_trajectory_to_waypoints(c_frames, ref_pos)
            if mapping:
                mapped_candidates.append((c_frames, mapping, safe_limit, is_ghost))

        # Slice track into segments and select the fastest non-intercepting line per segment
        master = [dict(f) for f in normalized_base]
        seg_len = self.segment_length
        n_segments = max(1, (n_waypoints - 1 + seg_len - 1) // seg_len)

        improved_segments = 0
        for s_idx in range(n_segments):
            i_start = s_idx * seg_len
            i_end = min(n_waypoints - 1, (s_idx + 1) * seg_len)
            if i_end <= i_start + 2:
                continue

            seg_vec = ref_pos[i_end] - ref_pos[i_start]
            seg_dist = max(1.0, float(np.linalg.norm(seg_vec)))

            best_score = -1.0
            best_cand = None
            surviving_lateral_offsets = {i: [0.0] for i in range(i_start, i_end + 1)}

            for c_frames, mapping, safe_limit, is_ghost in mapped_candidates:
                # Must survive through the entire segment k AND into segment k+1 (non-intercepting)
                if not is_ghost and safe_limit < i_end:
                    continue
                if i_start not in mapping or i_end not in mapping:
                    continue

                t_start = mapping[i_start]
                t_end = mapping[i_end]
                if t_end <= t_start:
                    continue

                # Check if trajectory stays within C# obstacle-free corridor bounds
                in_corridor = True
                seg_offsets = {}
                for i_wp in range(i_start, i_end + 1):
                    t_wp = mapping.get(i_wp)
                    if t_wp is None:
                        # Interpolate index
                        alpha = (i_wp - i_start) / float(max(1, i_end - i_start))
                        t_wp = int(round(t_start + alpha * (t_end - t_start)))
                    t_wp = max(0, min(len(c_frames) - 1, t_wp))
                    pt = np.array(c_frames[t_wp]['p'], dtype=np.float32)
                    lat_d = float(np.dot(pt - ref_pos[i_wp], rights[i_wp]))
                    lc = normalized_base[i_wp]['lc']
                    rc = normalized_base[i_wp]['rc']
                    if lat_d < (lc - 0.75) or lat_d > (rc + 0.75):
                        in_corridor = False
                        break
                    seg_offsets[i_wp] = (lat_d, t_wp)

                if not in_corridor:
                    continue

                for i_wp, (lat_d, _) in seg_offsets.items():
                    surviving_lateral_offsets[i_wp].append(lat_d)

                # Calculate elapsed segment time dt and exit speed
                f_start = c_frames[t_start]
                f_end = c_frames[t_end]
                if 't' in f_start and 't' in f_end and float(f_end['t']) > float(f_start['t']):
                    dt = float(f_end['t']) - float(f_start['t'])
                else:
                    # Recorded AI runs step at ~50Hz (0.02s per frame), GTR downsampled frames at ~0.1s
                    step_dt = 0.10 if is_ghost else 0.02
                    dt = max(0.02, (t_end - t_start) * step_dt)

                exit_speed = float(f_end.get('s', 15.0))
                avg_speed = seg_dist / max(0.05, dt)

                # Sanity check against physics teleportation glitches (>65 m/s)
                if avg_speed > 65.0:
                    continue

                score = avg_speed * 0.65 + exit_speed * 0.35
                # Require a meaningful >15% speed advantage before splicing a different trajectory (prevents micro-kinks)
                threshold = best_score * 1.15 if (best_cand is not None and best_cand[0] is normalized_base and c_frames is not normalized_base) else best_score
                if score > threshold:
                    best_score = score
                    best_cand = (c_frames, seg_offsets, is_ghost)

            self.segment_best_scores[s_idx] = best_score

            # Update corridor width and target waypoint positions from best non-intercepting line
            for i_wp in range(i_start, i_end + 1):
                offsets_list = surviving_lateral_offsets.get(i_wp, [0.0])
                emp_min = float(np.min(offsets_list)) - 0.8
                emp_max = float(np.max(offsets_list)) + 0.8
                # Combine C# physics obstacle corridor with empirical non-intercepting envelope
                lc = max(normalized_base[i_wp]['lc'], emp_min)
                rc = min(normalized_base[i_wp]['rc'], emp_max)
                if rc - lc < 1.2:
                    lc = normalized_base[i_wp]['lc']
                    rc = normalized_base[i_wp]['rc']
                master[i_wp]['lc'] = round(float(lc), 2)
                master[i_wp]['rc'] = round(float(rc), 2)

            if best_cand is not None:
                c_frames, seg_offsets, is_ghost = best_cand
                if c_frames is not normalized_base:
                    improved_segments += 1
                for i_wp in range(i_start, i_end + 1):
                    lat_d, t_wp = seg_offsets[i_wp]
                    cf = c_frames[t_wp]
                    # Keep target line safely inside the C# obstacle-free corridor [lc + margin, rc - margin]
                    lc = master[i_wp]['lc']
                    rc = master[i_wp]['rc']
                    margin = min(0.6, (rc - lc) * 0.3)
                    safe_lat = float(np.clip(lat_d, lc + margin, rc - margin))
                    # Shift position along right vector to match safe non-intercepting lateral offset
                    new_pos = ref_pos[i_wp] + rights[i_wp] * safe_lat
                    master[i_wp]['p'] = [round(float(new_pos[0]), 3), round(float(new_pos[1]), 3), round(float(new_pos[2]), 3)]
                    master[i_wp]['s'] = round(max(float(normalized_base[i_wp]['s']), float(cf.get('s', 15.0))), 2)
                    master[i_wp]['so'] = round(safe_lat, 2)

        # Smooth lateral offsets across segment boundaries so transitions are C1-continuous (no 50-80 deg kinks!)
        self._smooth_master_line(master, ref_pos, rights)

        self.master_frames = master
        self._save_strategy_cache()
        print(
            f"[TrackAnalyzer] Built Master Strategic Racing Line for '{self.level_hash}' "
            f"({n_waypoints} waypoints, {len(mapped_candidates)} valid non-intercepting trajectories analyzed, "
            f"{improved_segments}/{n_segments} segments upgraded from faster runs)."
        )
        return self.master_frames

    def _smooth_master_line(self, master, ref_pos, rights):
        """
        Multi-pass Gaussian smoothing on lateral offsets (`so`) with corridor-noise filtering.
        Guarantees:
        1. `0.0` (the verified human median ghost) is always inside `[lc, rc]` so noisy single-frame
           corridor raycasts never push the line sideways into a wall or create zigzags.
        2. Smooths `so` cleanly across segment boundaries (max lateral slew ~0.15m/waypoint).
        """
        n_waypoints = len(master)
        if n_waypoints <= 4:
            return

        lats = np.array([float(f.get('so', 0.0)) for f in master], dtype=np.float32)
        lcs = np.array([min(-0.6, float(f.get('lc', -3.0))) for f in master], dtype=np.float32)
        rcs = np.array([max(0.6, float(f.get('rc', 3.0))) for f in master], dtype=np.float32)

        # First clamp initial offsets inside safe corridor, and add asymmetric obstacle clearance
        # whenever one side has a tight obstacle (<1.2m) and the opposite side has wide-open road (>2.0m)!
        for i in range(1, n_waypoints - 1):
            margin = min(0.5, (rcs[i] - lcs[i]) * 0.25)
            lo = min(0.0, lcs[i] + margin)
            hi = max(0.0, rcs[i] - margin)
            lats[i] = float(np.clip(lats[i], lo, hi))
            if lcs[i] > -0.75 and rcs[i] > 2.0:
                safe_push = min(0.45, (lcs[i] + rcs[i]) * 0.25)
                lats[i] = max(lats[i], safe_push)
            elif rcs[i] < 0.75 and lcs[i] < -2.0:
                safe_push = max(-0.45, (lcs[i] + rcs[i]) * 0.25)
                lats[i] = min(lats[i], safe_push)

        # 10 passes of [0.25, 0.50, 0.25] binomial smoothing (~Gaussian sigma=2.2 waypoints)
        for _ in range(10):
            next_lats = lats.copy()
            next_lats[1:-1] = 0.25 * lats[:-2] + 0.50 * lats[1:-1] + 0.25 * lats[2:]
            next_lats[0] = 0.0
            next_lats[-1] = 0.0
            # Keep narrow pinch points safe from obstacle edges
            for i in range(1, n_waypoints - 1):
                if rcs[i] <= 2.2 and lcs[i] >= -2.2:
                    next_lats[i] = float(np.clip(next_lats[i], lcs[i] + 0.5, rcs[i] - 0.5))
                elif rcs[i] <= 2.0 and next_lats[i] > 0.0:
                    next_lats[i] = 0.0
                elif lcs[i] >= -2.0 and next_lats[i] < 0.0:
                    next_lats[i] = 0.0
            lats = next_lats

        for i in range(n_waypoints):
            new_pos = ref_pos[i] + rights[i] * float(lats[i])
            master[i]['p'] = [round(float(new_pos[0]), 3), round(float(new_pos[1]), 3), round(float(new_pos[2]), 3)]
            master[i]['so'] = round(float(lats[i]), 2)
            master[i]['lc'] = round(float(lcs[i]), 2)
            master[i]['rc'] = round(float(rcs[i]), 2)

    def update_from_episode(self, episode_frames, furthest_ghost_index, termination_reason):
        """
        Online self-improvement: checks if the just-completed episode traversed any segment k
        without intercepting an object (and survived segment k+1) faster than the current
        Master Strategic Racing Line.
        """
        if termination_reason != "Finished":
            return False
        if not self.master_frames or not self.base_frames or not episode_frames or len(episode_frames) < 35:
            return False

        n_waypoints = len(self.base_frames)
        ref_pos = np.array([f['p'] for f in self.base_frames], dtype=np.float32)
        p0 = np.array(episode_frames[0]['p'], dtype=np.float32)
        if float(np.linalg.norm(p0 - ref_pos[0])) > 12.0:
            return False

        safe_limit = (n_waypoints - 1) if termination_reason == "Finished" else (furthest_ghost_index - 20)
        if safe_limit < self.segment_length:
            return False

        mapping = self._map_trajectory_to_waypoints(episode_frames, ref_pos)
        if not mapping:
            return False

        seg_len = self.segment_length
        n_segments = max(1, (n_waypoints - 1 + seg_len - 1) // seg_len)
        upgraded = 0

        for s_idx in range(n_segments):
            i_start = s_idx * seg_len
            i_end = min(n_waypoints - 1, (s_idx + 1) * seg_len)
            if i_end > safe_limit or i_start not in mapping or i_end not in mapping:
                continue

            t_start = mapping[i_start]
            t_end = mapping[i_end]
            if t_end <= t_start:
                continue

            seg_vec = ref_pos[i_end] - ref_pos[i_start]
            seg_dist = max(1.0, float(np.linalg.norm(seg_vec)))
            dt = max(0.02, (t_end - t_start) * 0.02)
            exit_speed = float(episode_frames[t_end].get('s', 15.0))
            avg_speed = seg_dist / dt
            if avg_speed > 65.0:
                continue

            score = avg_speed * 0.65 + exit_speed * 0.35
            prev_best = self.segment_best_scores.get(s_idx, -1.0)
            if score > prev_best * 1.15:  # Require >15% speed improvement to prevent micro-kinks
                self.segment_best_scores[s_idx] = score
                upgraded += 1
                for i_wp in range(i_start, i_end + 1):
                    alpha = (i_wp - i_start) / float(max(1, i_end - i_start))
                    t_wp = mapping.get(i_wp, int(round(t_start + alpha * (t_end - t_start))))
                    t_wp = max(0, min(len(episode_frames) - 1, t_wp))
                    pt = np.array(episode_frames[t_wp]['p'], dtype=np.float32)
                    lat_d = float(np.dot(pt - ref_pos[i_wp], self.rights[i_wp]))
                    lc = self.master_frames[i_wp]['lc']
                    rc = self.master_frames[i_wp]['rc']
                    margin = min(0.6, (rc - lc) * 0.3)
                    safe_lat = float(np.clip(lat_d, lc + margin, rc - margin))
                    new_pos = ref_pos[i_wp] + self.rights[i_wp] * safe_lat
                    self.master_frames[i_wp]['p'] = [
                        round(float(new_pos[0]), 3),
                        round(float(new_pos[1]), 3),
                        round(float(new_pos[2]), 3)
                    ]
                    self.master_frames[i_wp]['s'] = round(
                        max(float(self.master_frames[i_wp]['s']), float(episode_frames[t_wp].get('s', 15.0))), 2
                    )
                    self.master_frames[i_wp]['so'] = round(safe_lat, 2)

        if upgraded > 0:
            self._smooth_master_line(self.master_frames, ref_pos, self.rights)
            self._save_strategy_cache()
            print(f"[TrackAnalyzer] Online Race-Line Upgrade: Improved {upgraded} segment(s) with faster non-intercepting trajectory!")
            return True
        return False

    def _save_strategy_cache(self):
        if not self.level_hash or not self.master_frames:
            return
        cache_path = os.path.join(self.cache_dir, f"{self.level_hash}_strategy.json")
        try:
            payload = {
                "LevelHash": self.level_hash,
                "UpdatedAt": int(time.time()),
                "FrameCount": len(self.master_frames),
                "Frames": self.master_frames
            }
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(payload, f)
        except Exception:
            pass
