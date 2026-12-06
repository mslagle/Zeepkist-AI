import argparse
import json
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stable_baselines3 import PPO
from zeep_env import ZeepkistEnv
from beat_author import (
    MODEL_PATH,
    eval_pure_nn,
    finetune_bc,
    get_finishes,
    teacher_action,
    teacher_short_horizon,
    update_replay_buffer,
)
from run_abc_campaign import launch_track, load_results, parse_finish_time, save_results

WARM_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "warm_cache")
os.makedirs(WARM_CACHE_DIR, exist_ok=True)


def warm_cache_path(uid):
    return os.path.join(WARM_CACHE_DIR, f"warm_{uid}.pt")


def save_warm_policy(uid, state_dict, ghost_choice="auto"):
    try:
        import torch
        tmp_p = warm_cache_path(uid) + ".tmp"
        torch.save({"state_dict": state_dict, "ghost": ghost_choice}, tmp_p)
        os.replace(tmp_p, warm_cache_path(uid))
    except Exception:
        pass


def load_warm_policy(uid):
    p = warm_cache_path(uid)
    if not os.path.exists(p):
        return None
    try:
        import torch
        return torch.load(p, map_location="cpu", weights_only=False)
    except Exception:
        return None


def compute_patched_action(env, obs, cfg, patches, wp_override=None):
    """Computes teacher action with optional waypoint-local patches [(w0, w1, ptype, val), ...]."""
    wp = env.last_ghost_index if wp_override is None else wp_override
    lat_bias = 0.0
    force_arms = False
    force_brake = False
    force_speed_match = False
    steer_cap = 1.0
    steer_override = None

    for (w0, w1, ptype, val) in patches:
        if w0 <= wp <= w1:
            if ptype == "lat":
                lat_bias += val
            elif ptype == "arms":
                force_arms = True
            elif ptype == "brake":
                force_brake = True
            elif ptype == "speed_match":
                force_speed_match = True
            elif ptype == "cap":
                steer_cap = min(steer_cap, val)
            elif ptype == "override":
                steer_override = val

    # Apply lateral bias to obs copy cleanly (obs[7]=rel_x, obs[23]=lh1_x, obs[26]=lh2_x)
    if abs(lat_bias) > 1e-4:
        obs_mod = obs.copy()
        obs_mod[7] += lat_bias
        obs_mod[23] += lat_bias
        obs_mod[26] += lat_bias
    else:
        obs_mod = obs

    if cfg.get("short_horizon", False) and wp_override is None:
        act = teacher_short_horizon(
            env, obs_mod,
            lead_wps=cfg.get("lead_wps", 4),
            k_a=cfg.get("gain", 3.4),
            k_h=cfg.get("kh", 1.2),
            k_x=cfg.get("rx_gain", 0.40),
            k_d=cfg.get("kd", 0.14),
            use_ghost_ab=cfg.get("use_ghost_ab", True),
            match_speed=cfg.get("match_speed", False) or force_speed_match,
        )
        # Re-apply lat_bias directly on steering for short_horizon since it reads env.ghost_frames
        if abs(lat_bias) > 1e-4 and obs[54] >= 0.5:
            act[0] = float(np.clip(act[0] + lat_bias * 0.32, -1.0, 1.0))
    else:
        act = teacher_action(
            obs_mod,
            a1_w=cfg.get("a1_w", 0.80 if cfg.get("short_horizon", False) else 0.65),
            gain=cfg.get("gain", 2.2),
            rx_gain=cfg.get("rx_gain", 0.28),
            kd=cfg.get("kd", 0.16),
            kh=cfg.get("kh", 1.6),
            use_lidar=cfg.get("use_lidar", False),
            use_ghost_ab=cfg.get("use_ghost_ab", True),
            match_speed=cfg.get("match_speed", False) or force_speed_match,
        )

    if steer_override is not None and obs[54] >= 0.5:
        act[0] = float(np.clip(steer_override, -1.0, 1.0))
    elif steer_cap < 0.99:
        act[0] = float(np.clip(act[0], -steer_cap, steer_cap))
    if force_arms and obs[54] >= 0.5:
        act[2] = 1.0
    if force_brake and obs[54] >= 0.5:
        act[1] = 1.0
        act[2] = 1.0
    return act


def run_patched_teacher(env, cfg, patches, max_steps=12000, verbose=False):
    for attempt in range(2):
        obs, info = env.reset()
        n_wps = len(env.ghost_frames) if env.ghost_frames else 1
        n_before = len(get_finishes())
        t0 = time.time()
        obs_list, act_list, wp_list = [], [], []
        max_wp = 0
        for step in range(max_steps):
            wp_cur = env.last_ghost_index
            act = compute_patched_action(env, obs, cfg, patches)
            obs_list.append(obs.copy())
            act_list.append(act.copy())
            wp_list.append(wp_cur)
            obs, rew, term, trunc, info = env.step(act)
            wp = env.last_ghost_index
            if wp > max_wp:
                max_wp = wp
            if term or trunc:
                # At 3.0x speed, occasionally a stale crash packet arrives within 20 steps of spawn; retry once cleanly
                if attempt == 0 and step <= 25 and max_wp <= 2:
                    time.sleep(0.5)
                    break
                time.sleep(1.5)
                fins = get_finishes()
                new_fin = fins[n_before:] if len(fins) > n_before else []
                reason = info.get("termination_reason")
                t_fin = parse_finish_time(new_fin) if reason == "Finished" else None
                beat = any("BeatAuthor=True" in l for l in new_fin)
                ok = (reason == "Finished" or wp >= n_wps - 5)
                if verbose:
                    print(f"  [RUN] Reason={reason} wp={wp}/{n_wps} (max={max_wp}) t={t_fin} beat={beat} wall={time.time()-t0:.1f}s", flush=True)
                return ok, beat, max_wp, n_wps, t_fin, reason, obs_list, act_list, wp_list
        else:
            return False, False, max_wp, n_wps, None, "MaxSteps", obs_list, act_list, wp_list
    return False, False, 0, 1, None, "StaleReset", [], [], []


def build_weighted_bc_dataset(obs_l, act_l, wp_l, patches, crash_wps=None):
    """Upweights critical patch windows (5x) and NN crash zones (6x) so BC never misses localized maneuvers."""
    out_obs = list(obs_l)
    out_act = list(act_l)
    if not wp_l or len(wp_l) != len(obs_l):
        return out_obs, out_act

    for (w0, w1, _, _) in (patches or []):
        lo, hi = w0 - 15, w1 + 15
        idxs = [i for i, w in enumerate(wp_l) if lo <= w <= hi]
        if idxs:
            for _ in range(3):
                out_obs.extend(obs_l[i] for i in idxs)
                out_act.extend(act_l[i] for i in idxs)

    for cwp in (crash_wps or []):
        lo, hi = cwp - 45, cwp + 20
        idxs = [i for i, w in enumerate(wp_l) if lo <= w <= hi]
        if idxs:
            for _ in range(3):
                out_obs.extend(obs_l[i] for i in idxs)
                out_act.extend(act_l[i] for i in idxs)

    return out_obs, out_act


ALL_CAMPAIGN_TRACKS = (
    [f"EZ0{i}" for i in range(1, 7)]
    + [f"ea{i}" for i in range(1, 25)]
    + [f"eab{i}" for i in range(1, 7)]
    + [f"eac{i}" for i in range(1, 7)]
)

PATCH_DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "best_patches.json")


def load_patch_db():
    if os.path.exists(PATCH_DB_PATH):
        try:
            with open(PATCH_DB_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_patch_entry(uid, g_choice, cfg, patches, cur_wp, n_wps, t_fin=None):
    db = load_patch_db()
    prev = db.get(uid)
    prog = cur_wp / max(1, n_wps)
    prev_prog = (prev.get("cur_wp", 0) / max(1, prev.get("n_wps", 1))) if prev else -1.0
    prev_t = prev.get("t_fin") if prev else None
    better = (
        prev is None
        or (t_fin is not None and (prev_t is None or t_fin < prev_t))
        or (prev_t is None and prog > prev_prog + 0.02)
    )
    if better:
        db[uid] = {
            "ghost": g_choice,
            "cfg": cfg,
            "patches": [list(p) for p in patches],
            "cur_wp": int(cur_wp),
            "n_wps": int(n_wps),
            "t_fin": t_fin,
        }
        try:
            with open(PATCH_DB_PATH, "w", encoding="utf-8") as f:
                json.dump(db, f, indent=2)
        except Exception:
            pass


def solve_single_track(uid, no_launch=False, track_timeout=600.0, complete_only=False):
    t_track_start = time.time()
    deadline = t_track_start + float(track_timeout) if track_timeout and track_timeout > 0 else float("inf")

    def timed_out():
        return time.time() >= deadline

    if no_launch:
        import socket, struct
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(10.0)
        s.connect(("127.0.0.1", 9092))
        length = struct.unpack("<i", s.recv(4))[0]
        buf = b""
        while len(buf) < length:
            chunk = s.recv(min(65536, length - len(buf)))
            if not chunk:
                break
            buf += chunk
        s.close()
        author_time = float(json.loads(buf.decode("utf-8")).get("AuthorTime", 0.0))
        print(f"[ATTACH] Attached to running '{uid}' (Author={author_time:.3f}s)", flush=True)
    else:
        author_time = launch_track(uid)
    os.environ["ZEEP_GHOST_CHOICE"] = "auto"
    env = ZeepkistEnv(instance_id=0)
    model = PPO.load(MODEL_PATH, device="cpu")
    best_nn_time = None

    try:
        import copy, torch
        # 1. Zero-shot pure NN check at matched 3.0x speed
        env.set_game_speed(3.0)
        beat, reason, wp, n_wps, _, _, fins = eval_pure_nn(env, model, label=f"{uid} INIT", verbose=False)
        init_t = parse_finish_time(fins) if reason == "Finished" else None
        best_verify_state = None
        best_g = "auto"
        skip_to_ppo = False
        if init_t is not None:
            best_nn_time = init_t
            best_verify_state = copy.deepcopy(model.policy.state_dict())
            save_warm_policy(uid, best_verify_state, ghost_choice="auto")
            skip_to_ppo = True
        if beat:
            return {"status": "BEATEN", "time": init_t, "author": author_time, "method": "zero_shot_nn"}
        if complete_only and init_t is not None:
            return {"status": "NEEDS_TUNING", "time": init_t, "author": author_time, "reason": "Finished"}
        if timed_out():
            return {"status": "NEEDS_TUNING", "time": best_nn_time, "author": author_time, "reason": "Finished" if best_nn_time else "timeout_10m"}

        # 1.2. Warm-start check for Completed tracks: immediately resume from cached clean-finish weights at 1.0x!
        if not skip_to_ppo:
            warm = load_warm_policy(uid)
            if warm and "state_dict" in warm:
                wg = warm.get("ghost", "auto")
                os.environ["ZEEP_GHOST_CHOICE"] = wg
                env.ghost_frames = None
                prev_sd = copy.deepcopy(model.policy.state_dict())
                try:
                    model.policy.load_state_dict(warm["state_dict"])
                    w_beat, w_reason, w_wp, w_nwps, _, _, w_fins = eval_pure_nn(env, model, label=f"{uid} WARM", verbose=False)
                    w_t = parse_finish_time(w_fins) if w_reason == "Finished" else None
                    if w_beat:
                        tmp_p = MODEL_PATH + ".tmp.zip"
                        model.save(tmp_p)
                        os.replace(tmp_p, MODEL_PATH)
                        return {"status": "BEATEN", "time": w_t, "author": author_time, "method": f"warm_start_{wg}"}
                    if w_t is not None:
                        print(f"[WARM START] {uid} loaded cached clean-finish policy ({w_t:.3f}s on {wg}) -> jumping straight to PPO SPEED!", flush=True)
                        best_nn_time = w_t
                        best_verify_state = copy.deepcopy(model.policy.state_dict())
                        best_g = wg
                        skip_to_ppo = True
                    else:
                        model.policy.load_state_dict(prev_sd)
                except Exception:
                    model.policy.load_state_dict(prev_sd)

        # Helper: Surgical Live PPO Speed-Optimization Burst (3.0x rollouts + 1.0x precision evals + Critic warmup + Rollback Guard)
        def run_ppo_speed_burst(cur_best_time, init_state, ghost_name):
            nonlocal best_nn_time
            if cur_best_time is None or init_state is None or timed_out() or (deadline - time.time()) < 55.0:
                return None
            model.policy.load_state_dict(init_state)
            print(f"[PPO SPEED] {uid} finishes cleanly ({cur_best_time:.3f}s vs Author {author_time:.3f}s) with {deadline - time.time():.0f}s left. Calibrating critic (3.0x) & running surgical RL speed burst...", flush=True)
            best_state = copy.deepcopy(init_state)
            try:
                model.set_env(env)
                model.ent_coef = 0.0015
                model.target_kl = 0.012
                model.clip_range = lambda _: 0.12
                model.n_epochs = 5
                model.batch_size = 256
                if hasattr(model.policy, "log_std"):
                    with torch.no_grad():
                        model.policy.log_std.data.fill_(-2.6)
                # Critic warmup at 3.0x: freeze actor for 1 quick 2048-step rollout
                env.set_game_speed(3.0)
                actor_params = list(model.policy.mlp_extractor.policy_net.parameters()) + list(model.policy.action_net.parameters())
                if hasattr(model.policy, "log_std"):
                    actor_params.append(model.policy.log_std)
                for p in actor_params:
                    p.requires_grad_(False)
                model.learning_rate = 3.0e-4
                model.lr_schedule = lambda _: 3.0e-4
                model.learn(total_timesteps=2048, reset_num_timesteps=False, progress_bar=False)
                for p in actor_params:
                    p.requires_grad_(True)
                best_state = copy.deepcopy(model.policy.state_dict())
                if hasattr(model.policy, "log_std"):
                    with torch.no_grad():
                        model.policy.log_std.data.fill_(-2.6)
                model.learning_rate = 7.0e-5
                model.lr_schedule = lambda _: 7.0e-5
                ppo_iter = 0
                miss_streak = 0
                while ppo_iter < 12 and (deadline - time.time()) >= 45.0:
                    ppo_iter += 1
                    env.set_game_speed(3.0)
                    model.learn(total_timesteps=4096, reset_num_timesteps=False, progress_bar=False)
                    beat, reason, wp, n_wps, _, _, fins = eval_pure_nn(env, model, label=f"{uid} PPO#{ppo_iter}", verbose=False)
                    p_fin = parse_finish_time(fins) if reason == "Finished" else None
                    if p_fin is not None and p_fin < best_nn_time:
                        print(f"  [PPO IMPROVED] {uid} {best_nn_time:.3f}s -> {p_fin:.3f}s (Author {author_time:.3f}s)!", flush=True)
                        best_nn_time = p_fin
                        best_state = copy.deepcopy(model.policy.state_dict())
                        miss_streak = 0
                        save_warm_policy(uid, best_state, ghost_choice=ghost_name)
                        tmp_p = MODEL_PATH + ".tmp.zip"
                        model.save(tmp_p)
                        os.replace(tmp_p, MODEL_PATH)
                    elif p_fin is None:
                        miss_streak += 1
                        if miss_streak >= 2:
                            model.policy.load_state_dict(best_state)
                            miss_streak = 0
                    if beat:
                        return {"status": "BEATEN", "time": p_fin, "author": author_time, "method": f"ppo_speed_i{ppo_iter}_{ghost_name}"}
                model.policy.load_state_dict(best_state)
                tmp_p = MODEL_PATH + ".tmp.zip"
                model.save(tmp_p)
                os.replace(tmp_p, MODEL_PATH)
            except Exception as e:
                print(f"  [PPO WARN] {uid} PPO burst skipped/rolled back: {e}", flush=True)
                try:
                    model.policy.load_state_dict(best_state)
                except Exception:
                    pass
            return None

        if skip_to_ppo:
            ppo_res = run_ppo_speed_burst(best_nn_time, best_verify_state, best_g)
            if ppo_res is not None:
                return ppo_res
            # If warm-start PPO didn't beat AT yet and we still have >180s, fall through to find a faster teacher line!
            if timed_out() or (deadline - time.time()) < 180.0:
                return {"status": "NEEDS_TUNING", "time": best_nn_time, "author": author_time, "reason": "Finished"}
            skip_to_ppo = False

        # 1.5. Resume from persistent patch memory if we already made progress on a previous cycle!
        best = None  # (score, g_choice, cfg, patches, ok, beat, obs_list, act_list, wp_list, max_wp, n_wps, t_fin)
        best_fast_unfin = None  # Best unfinished run on a ghost whose own time < author_time - 0.5s
        saved_entry = load_patch_db().get(uid)
        skip_scan = skip_to_ppo
        if saved_entry and not skip_to_ppo and not timed_out():
            sg = saved_entry["ghost"]
            scfg = saved_entry["cfg"]
            spatches = [tuple(p) for p in saved_entry.get("patches", [])]
            os.environ["ZEEP_GHOST_CHOICE"] = sg
            env.ghost_frames = None
            env.set_game_speed(3.0)
            ok, t_beat, max_wp, n_wps, t_fin, reason, obs_l, act_l, wp_l = run_patched_teacher(env, scfg, spatches, verbose=True)
            prog = max_wp / max(1, n_wps)
            print(f"[RESUME PATCH] {uid} ({sg}, {len(spatches)} patches) -> wp={max_wp}/{n_wps} ({prog*100:.0f}%) ok={ok} beat={t_beat} t={t_fin}", flush=True)
            env.set_game_speed(3.0)
            if ok and t_beat:
                score = 2000.0 - (t_fin or 999.0)
                skip_scan = True
            elif ok and t_fin is not None:
                score = 500.0 - t_fin
                # Only skip scanning faster ghosts if saved finish is already within 1.5s of Author Time!
                skip_scan = (t_fin - author_time) <= 1.5
            elif prog >= 0.45:
                score = prog * 10.0
                skip_scan = True
            else:
                score = prog * 10.0
            best = (score, sg, scfg, spatches, ok, t_beat, obs_l, act_l, wp_l, max_wp, n_wps, t_fin)
            if not ok and prog >= 0.45:
                best_fast_unfin = best

        # 2. Fast-ghost-first baseline scan: at 3.0x speed we can test all 4 complementary controller archetypes quickly!
        ghost_choices = ["alt0", "alt1", "auto", "primary"]
        cfgs = [
            {"short_horizon": False, "a1_w": 0.88, "gain": 4.2, "kh": 0.0, "rx_gain": 0.35, "kd": 0.0,  "use_ghost_ab": False, "match_speed": False},
            {"short_horizon": False, "a1_w": 0.65, "gain": 2.2, "kh": 1.6, "rx_gain": 0.22, "kd": 0.18, "use_ghost_ab": False, "match_speed": False},
            {"short_horizon": True,  "lead_wps": 5, "gain": 3.0, "kh": 1.0, "rx_gain": 0.30, "kd": 0.16, "use_ghost_ab": False, "match_speed": False},
            {"short_horizon": True,  "lead_wps": 4, "gain": 3.4, "kh": 1.2, "rx_gain": 0.40, "kd": 0.14, "use_ghost_ab": True,  "match_speed": False},
        ]

        if not skip_scan:
            env.set_game_speed(3.0)
            for g_choice in ghost_choices:
                if timed_out():
                    print(f"[TIMEOUT] {uid} hit {track_timeout:.0f}s budget during scan.", flush=True)
                    break
                # Skip slower auto/primary if we already got >=65% progress on an Author-beating fast ghost (alt0/alt1)
                if g_choice in ("auto", "primary") and best_fast_unfin is not None and (best_fast_unfin[9] / max(1, best_fast_unfin[10])) >= 0.65:
                    continue
                os.environ["ZEEP_GHOST_CHOICE"] = g_choice
                env.ghost_frames = None
                for ci, cfg in enumerate(cfgs):
                    if timed_out():
                        break
                    ok, t_beat, max_wp, n_wps, t_fin, reason, obs_l, act_l, wp_l = run_patched_teacher(env, cfg, [], verbose=True)
                    gh_t = float(env.ghost_frames[-1].get("t", 999.0)) if env.ghost_frames else 999.0
                    prog = max_wp / max(1, n_wps)
                    if ok and t_beat:
                        score = 2000.0 - (t_fin or 999.0)
                    elif ok and t_fin is not None:
                        score = 500.0 - t_fin
                    elif ok:
                        score = 100.0
                    else:
                        score = prog * 10.0
                    cand_tuple = (score, g_choice, cfg, [], ok, t_beat, obs_l, act_l, wp_l, max_wp, n_wps, t_fin)
                    if best is None or score > best[0]:
                        best = cand_tuple
                    # Track best unfinished candidate on a genuinely Author-beating fast ghost (alt0/alt1/auto/primary)
                    if not ok and g_choice in ("alt0", "alt1", "auto", "primary") and gh_t < (author_time - 0.5):
                        if best_fast_unfin is None or prog > (best_fast_unfin[9] / max(1, best_fast_unfin[10])):
                            best_fast_unfin = cand_tuple
                    if ok and t_beat:
                        print(f"[INSTANT WIN] {uid} teacher beat Author on {g_choice} cfg#{ci} ({t_fin}s vs {author_time:.3f}s)!", flush=True)
                        break
                if best and best[4] and best[5]:
                    break

        if best is None:
            return {"status": "NEEDS_TUNING", "time": best_nn_time, "author": author_time, "reason": "Finished" if best_nn_time else "timeout_10m"}

        def run_speed_polish(g_name, cfg_in, patches_in, t_in, beat_in, obs_in, act_in, wp_in):
            if timed_out() or (deadline - time.time()) <= 40.0:
                return cfg_in, patches_in, t_in, beat_in, obs_in, act_in, wp_in
            print(f"[SPEED POLISH] {uid} finished in {t_in}s vs Author {author_time:.3f}s on {g_name}. Trying low-drag speed variants...", flush=True)
            os.environ["ZEEP_GHOST_CHOICE"] = g_name
            env.ghost_frames = None
            polish_trials = [
                ("no_brakes",  {**cfg_in, "use_ghost_ab": False, "match_speed": False}, patches_in),
                ("low_drag",   {**cfg_in, "gain": round(cfg_in.get("gain", 3.0) * 0.72, 2), "rx_gain": round(cfg_in.get("rx_gain", 0.35) * 0.55, 2), "kd": round(max(0.10, cfg_in.get("kd", 0.0) * 1.2), 2), "use_ghost_ab": False, "match_speed": False}, patches_in),
                ("crisp_fast", {**cfg_in, "gain": round(cfg_in.get("gain", 3.0) * 0.85, 2), "kh": round(cfg_in.get("kh", 0.0) * 0.7, 2), "rx_gain": round(cfg_in.get("rx_gain", 0.35) * 0.65, 2), "use_ghost_ab": False, "match_speed": False}, patches_in),
                ("tight_la",   {**cfg_in, "a1_w": 0.92, "gain": round(cfg_in.get("gain", 3.0) * 0.80, 2), "rx_gain": round(cfg_in.get("rx_gain", 0.35) * 0.45, 2), "use_ghost_ab": False, "match_speed": False}, patches_in),
            ]
            if any(p[2] in ("arms", "brake") for p in patches_in):
                trimmed = [
                    (int(p[0] + 0.4 * (p[1] - p[0])), p[1], p[2], p[3]) if p[2] in ("arms", "brake") else p
                    for p in patches_in
                ]
                polish_trials.insert(0, ("trim_brake", cfg_in, trimmed))
            for pname, pcfg, ppatches in polish_trials:
                if timed_out():
                    break
                c_ok, c_beat, c_max_wp, _, c_tfin, c_reason, c_obs, c_act, c_wp = run_patched_teacher(env, pcfg, ppatches, verbose=False)
                print(f"    polish {pname:10s} -> ok={c_ok} beat={c_beat} t={c_tfin} ({c_reason})", flush=True)
                if c_ok and c_tfin is not None and (t_in is None or c_tfin < t_in):
                    t_in, beat_in, obs_in, act_in, wp_in, cfg_in, patches_in = c_tfin, c_beat, c_obs, c_act, c_wp, pcfg, ppatches
                    save_patch_entry(uid, g_name, cfg_in, patches_in, c_max_wp, len(env.ghost_frames) if env.ghost_frames else max(1, c_max_wp), t_in)
                    if c_beat:
                        print(f"  [SPEED POLISH WIN] {uid} beat Author ({c_tfin}s vs {author_time:.3f}s) via {pname}!", flush=True)
                        break
            return cfg_in, patches_in, t_in, beat_in, obs_in, act_in, wp_in

        # 3a. If we already have a clean finish, speed-polish it FIRST (starting with no_brakes)!
        if best and best[4] and not best[5] and best[11] is not None:
            p_cfg, p_pat, p_t, p_beat, p_obs, p_act, p_wp = run_speed_polish(
                best[1], best[2], best[3], best[11], best[5], best[6], best[7], best[8]
            )
            best = (2000.0 - p_t if p_beat else 500.0 - p_t, best[1], p_cfg, p_pat, True, p_beat, p_obs, p_act, p_wp, best[9], best[10], p_t)

        # 3b. If best baseline still didn't beat Author Time, keep clean finish as fallback while patching the furthest fast ghost!
        best_clean_finish = best if (best and best[4]) else None
        if best and best[4] and not best[5] and best_fast_unfin is not None:
            print(f"[SWITCH TO FAST GHOST] Best finish ({best[11]}s) didn't beat Author ({author_time:.3f}s). Patching fast ghost '{best_fast_unfin[1]}' from wp={best_fast_unfin[9]}/{best_fast_unfin[10]}...", flush=True)
            best = best_fast_unfin

        _, best_g, best_cfg, patches, ok, t_beat, obs_l, act_l, wp_l, cur_wp, n_wps, t_fin = best
        os.environ["ZEEP_GHOST_CHOICE"] = best_g
        env.ghost_frames = None

        patch_iters = 0
        rng = np.random.default_rng(int(time.time() * 1000) % (2**32 - 1))
        while not ok and patch_iters < 10 and not timed_out():
            patch_iters += 1
            c_wp = cur_wp
            print(f"[PATCH ITER {patch_iters}] {uid} ({best_g}) stuck at wp={c_wp}/{n_wps} ({deadline - time.time():.0f}s left). Trying diverse local + wide + takeoff patches...", flush=True)
            j1 = float(rng.uniform(-0.4, 0.4))
            j2 = int(rng.integers(-6, 7))
            candidates = [
                (max(0, c_wp - 35 + j2), min(n_wps - 1, c_wp + 5), "lat", round(-1.8 + j1, 2)),
                (max(0, c_wp - 35 + j2), min(n_wps - 1, c_wp + 5), "lat", round(+1.8 + j1, 2)),
                (max(0, c_wp - 40 + j2), min(n_wps - 1, c_wp + 5), "lat", round(-3.8 + j1, 2)),
                (max(0, c_wp - 40 + j2), min(n_wps - 1, c_wp + 5), "lat", round(+3.8 + j1, 2)),
                (max(0, c_wp - 35), max(0, c_wp - 8), "arms", 1.0),
                (max(0, c_wp - 35), max(0, c_wp - 8), "brake", 1.0),
                (max(0, c_wp - 30), min(n_wps - 1, c_wp + 5), "cap", 0.08),
                (max(0, c_wp - 35), min(n_wps - 1, c_wp + 5), "override", -0.75),
                (max(0, c_wp - 35), min(n_wps - 1, c_wp + 5), "override", +0.75),
                (max(0, c_wp - 75 + j2), max(0, c_wp - 25), "lat", round(-2.5 + j1, 2)),
                (max(0, c_wp - 75 + j2), max(0, c_wp - 25), "lat", round(+2.5 + j1, 2)),
                (max(0, c_wp - 75), max(0, c_wp - 25), "brake", 1.0),
                (max(0, c_wp - 45 + j2), min(n_wps - 1, c_wp + 5), "lat", round(-6.0 + j1, 2)),
                (max(0, c_wp - 45 + j2), min(n_wps - 1, c_wp + 5), "lat", round(+6.0 + j1, 2)),
                (max(0, c_wp - 110), max(0, c_wp - 50), "arms", 1.0),
                (max(0, c_wp - 110), max(0, c_wp - 50), "brake", 1.0),
                # Localized ghost speed-matching right before hairpins/ramps (keeps 100% full speed everywhere else!)
                (max(0, c_wp - 75), min(n_wps - 1, c_wp + 5), "speed_match", 1.0),
                (max(0, c_wp - 125), max(0, c_wp - 25), "speed_match", 1.0),
            ]
            improved = False
            best_cand = None
            for cand in candidates:
                if timed_out():
                    print(f"  [TIMEOUT] {uid} reached {track_timeout:.0f}s limit during patching.", flush=True)
                    break
                trial_patches = patches + [cand]
                c_ok, c_beat, c_max_wp, _, c_tfin, c_reason, c_obs, c_act, c_wp_l = run_patched_teacher(env, best_cfg, trial_patches, verbose=False)
                print(f"    patch {cand[2]}={cand[3]} [{cand[0]}..{cand[1]}] -> wp={c_max_wp}/{n_wps} ok={c_ok} beat={c_beat} t={c_tfin} ({c_reason})", flush=True)
                if c_ok or c_max_wp > cur_wp + 20:
                    if best_cand is None or (c_ok and c_beat) or (c_ok and not best_cand[0]) or (c_max_wp > best_cand[2] and not best_cand[0]):
                        best_cand = (c_ok, c_beat, c_max_wp, c_tfin, c_obs, c_act, c_wp_l, trial_patches)
                    if c_ok and c_beat:
                        break
            if best_cand is not None:
                ok, t_beat, cur_wp, t_fin, obs_l, act_l, wp_l, patches = best_cand
                improved = True
                save_patch_entry(uid, best_g, best_cfg, patches, cur_wp, n_wps, t_fin)
                print(f"  [PATCH ACCEPTED] {uid} advanced to wp={cur_wp}/{n_wps} (ok={ok}, beat={t_beat}, t={t_fin})", flush=True)
            if not improved:
                print(f"  [PATCH STOP] No local patch advanced past wp={c_wp}/{n_wps}.", flush=True)
                break

        # Fallback to clean finishing baseline if fast-ghost patching stalled OR produced a slower finish
        if best_clean_finish is not None and (
            not ok
            or (not t_beat and best_clean_finish[11] is not None and (t_fin is None or best_clean_finish[11] < t_fin))
        ):
            print(f"[FALLBACK TO CLEAN FINISH] Restoring faster clean finish ({best_clean_finish[11]}s on {best_clean_finish[1]}) for speed polish & BC.", flush=True)
            _, best_g, best_cfg, patches, ok, t_beat, obs_l, act_l, wp_l, cur_wp, n_wps, t_fin = best_clean_finish
            os.environ["ZEEP_GHOST_CHOICE"] = best_g
            env.ghost_frames = None

        # 3c. Post-patch Speed-polish stage if teacher finished cleanly but missed AT (skip in Phase 1 complete-only mode)
        if not complete_only and ok and not t_beat and patches:
            best_cfg, patches, t_fin, t_beat, obs_l, act_l, wp_l = run_speed_polish(
                best_g, best_cfg, patches, t_fin, t_beat, obs_l, act_l, wp_l
            )

        if not ok or len(obs_l) < 50:
            return {"status": "NEEDS_TUNING", "time": best_nn_time, "author": author_time, "reason": "Finished" if best_nn_time else f"stuck_wp_{cur_wp}_{n_wps}"}

        # Trim final 5 frames
        if len(obs_l) > 20:
            obs_l = obs_l[:-5]
            act_l = act_l[:-5]
            wp_l = wp_l[:-5]

        # 4. GPU-accelerated Cosine-BC with multi-track replay + crash-zone local DAgger + precision 1.0x pure NN verification!
        crash_wps = []
        dag_obs, dag_act = [], []
        tr_obs, tr_act = build_weighted_bc_dataset(obs_l, act_l, wp_l, patches, crash_wps)
        finetune_bc(env, model, tr_obs, tr_act, epochs=180, lr=2.2e-3, augment=True, replay_uid=uid)

        best_verify_state = None
        last_reason = None
        env.set_game_speed(3.0)
        for r in range(3):
            beat, reason, wp, n_wps, nn_obs, nn_wps, fins = eval_pure_nn(env, model, label=f"{uid} VERIFY R{r}", verbose=False)
            last_reason = reason
            v_fin = parse_finish_time(fins)
            if v_fin is not None and reason == "Finished":
                update_replay_buffer(uid, obs_l, act_l)
                if best_nn_time is None or v_fin < best_nn_time:
                    best_nn_time = v_fin
                    best_verify_state = copy.deepcopy(model.policy.state_dict())
                    save_warm_policy(uid, best_verify_state, ghost_choice=best_g)
                elif best_verify_state is None:
                    best_verify_state = copy.deepcopy(model.policy.state_dict())
            if beat:
                return {"status": "BEATEN", "time": v_fin, "author": author_time, "method": f"patched_r{r}_{best_g}_p{len(patches)}"}
            if reason == "Finished" and best_nn_time is not None:
                if complete_only:
                    return {"status": "NEEDS_TUNING", "time": best_nn_time, "author": author_time, "reason": "Finished"}
                # Pure NN already finishes cleanly — skip extra BC rounds and jump straight to live PPO SPEED!
                break
            if r < 2:
                if timed_out():
                    print(f"[TIMEOUT] {uid} hit {track_timeout:.0f}s budget during verification.", flush=True)
                    break
                if reason != "Finished":
                    crash_wps.append(wp)
                    # Crash-zone local patched-teacher DAgger: only label on-road approach frames [wp-70 .. wp-3]
                    added = 0
                    for o_nn, w_nn in zip(nn_obs, nn_wps):
                        if (wp - 70) <= w_nn <= (wp - 3) and abs(float(o_nn[7])) < 4.5:
                            a_fix = compute_patched_action(env, o_nn, best_cfg, patches, wp_override=w_nn)
                            dag_obs.append(o_nn)
                            dag_act.append(a_fix)
                            added += 1
                    print(f"  [BC FOCUS + LOCAL DAGGER] Upweighting wp={wp} (+/-45 wps) + {added} pre-crash recovery frames for R{r+1}...", flush=True)
                tr_obs, tr_act = build_weighted_bc_dataset(obs_l, act_l, wp_l, patches, crash_wps)
                if dag_obs:
                    tr_obs = tr_obs + dag_obs
                    tr_act = tr_act + dag_act
                finetune_bc(env, model, tr_obs, tr_act, epochs=110, lr=8.5e-4, augment=True, replay_uid=uid)

        # 5. Surgical Live PPO Speed-Optimization Burst (Phase 2 AT chasing only)
        if not complete_only:
            ppo_res = run_ppo_speed_burst(best_nn_time, best_verify_state, best_g)
            if ppo_res is not None:
                return ppo_res

        return {"status": "NEEDS_TUNING", "time": best_nn_time, "author": author_time, "reason": "Finished" if best_nn_time else last_reason}
    finally:
        os.environ["ZEEP_GHOST_CHOICE"] = "auto"
        env.close()


def load_all_game_tracks():
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "all_game_tracks.json")
    if not os.path.exists(p):
        return ALL_CAMPAIGN_TRACKS
    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)
    # Order from easiest/familiar series to hardest: EZ, A, B, C, D, E, F, G, H, I, L, CL, FL, OR, X, XG, Y
    series_order = ["EZ", "A", "B", "C", "D", "E", "F", "G", "H", "I", "L", "CL", "FL", "OR", "X", "XG", "Y"]
    import re
    def sort_key(item):
        nm = item["name"].replace("Level ", "")
        pref = re.sub(r"[-0-9]+$", "", nm)
        num_m = re.search(r"(\d+)$", nm)
        num = int(num_m.group(1)) if num_m else 0
        s_idx = series_order.index(pref) if pref in series_order else 99
        return (s_idx, num, item["uid"])
    data = [d for d in data if not str(d.get("uid", "")).upper().startswith("XG")]
    data.sort(key=sort_key)
    return [d["uid"] for d in data]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tracks", nargs="*")
    parser.add_argument("--all", action="store_true", help="Run all 42 EZ + A + B + C maps")
    parser.add_argument("--all-game", action="store_true", help="Run all 120 official Adventure maps in the entire game")
    parser.add_argument("--complete-first", action="store_true", help="Phase 1: Complete all uncompleted tracks first; Phase 2: Beat all AT times")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-launch", action="store_true")
    parser.add_argument("--track-timeout", type=float, default=600.0, help="Max seconds per track before moving on (default 600s)")
    parser.add_argument("--loop", action="store_true", help="Keep cycling until ALL tracks are completed and ALL Author Times are beaten")
    args = parser.parse_args()

    if args.all_game:
        track_list = load_all_game_tracks()
    elif args.all or not args.tracks:
        track_list = ALL_CAMPAIGN_TRACKS
    else:
        track_list = args.tracks

    results = load_results()
    cycle = 0

    while True:
        cycle += 1
        uncompleted = [
            u for u in track_list
            if results.get(u, {}).get("status") != "BEATEN" and results.get(u, {}).get("reason") != "Finished"
        ]
        unbeaten = [u for u in track_list if args.force or results.get(u, {}).get("status") != "BEATEN"]
        if not unbeaten:
            print("\n=== ALL TRACKS IN CAMPAIGN HAVE BEATEN AUTHOR TIME! ===", flush=True)
            break

        if args.complete_first and uncompleted:
            phase = 1
            # Try never-attempted OR previously-errored (e.g. GTR rate-limited) tracks first before retrying stuck maps!
            untried = [u for u in uncompleted if u not in results or results.get(u, {}).get("status") == "ERROR"]
            retried = [u for u in uncompleted if u not in untried]
            queue = untried + retried
            completed_cnt = len(track_list) - len(uncompleted)
            at_cnt = len(track_list) - len(unbeaten)
            print(f"\n================ PHASE 1 (COMPLETE ALL) CYCLE #{cycle} ({completed_cnt}/{len(track_list)} COMPLETED | {at_cnt} AT BROKEN | {len(untried)} UNTRIED/ERR) ================", flush=True)
        else:
            phase = 2
            queue = unbeaten
            print(f"\n================ PHASE 2 (BEAT ALL ATs) CYCLE #{cycle} ({len(track_list) - len(unbeaten)}/{len(track_list)} AT BROKEN) ================", flush=True)

        for uid in queue:
            print(f"\n==================== AUTO-SOLVE {uid} (phase={phase}, timeout={args.track_timeout:.0f}s) ====================", flush=True)
            prev = results.get(uid, {})
            prev_best_t = prev.get("time") if prev.get("reason") == "Finished" else None
            try:
                res = solve_single_track(uid, no_launch=args.no_launch, track_timeout=args.track_timeout, complete_only=(phase == 1))
            except Exception as e:
                print(f"[ERROR] {uid}: {e}", flush=True)
                if "Zeepkist.exe is not running" in str(e):
                    print("[STOP] Zeepkist.exe exited. Stopping campaign cleanly so no hidden window is spawned.", flush=True)
                    sys.exit(3)
                res = {"status": "ERROR", "error": str(e), "time": prev_best_t, "author": prev.get("author"), "reason": "Finished" if prev_best_t else "error"}
            # Preserve best verified Completed time across cycles
            if res.get("status") != "BEATEN" and prev_best_t is not None:
                if res.get("time") is None or prev_best_t < res["time"]:
                    res["time"] = prev_best_t
                    res["reason"] = "Finished"
            results[uid] = res
            save_results(results)
            print(f"[RESULT] {uid} -> {res}", flush=True)

        if not args.loop:
            break

    print("\n================ AUTO-SOLVE SUMMARY ================", flush=True)
    for uid in track_list:
        r = results.get(uid, {})
        print(f"  {uid:5s}: {r.get('status', 'UNKNOWN'):12s} | time={r.get('time')} | author={r.get('author')} | {r.get('method', r.get('reason', ''))}", flush=True)


if __name__ == "__main__":
    main()
