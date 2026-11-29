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
)
from run_abc_campaign import launch_track, load_results, parse_finish_time, save_results


def compute_patched_action(env, obs, cfg, patches):
    """Computes teacher action with optional waypoint-local patches [(w0, w1, ptype, val), ...]."""
    wp = env.last_ghost_index
    lat_bias = 0.0
    force_arms = False
    force_brake = False
    steer_cap = 1.0

    for (w0, w1, ptype, val) in patches:
        if w0 <= wp <= w1:
            if ptype == "lat":
                lat_bias += val
            elif ptype == "arms":
                force_arms = True
            elif ptype == "brake":
                force_brake = True
            elif ptype == "cap":
                steer_cap = min(steer_cap, val)

    # Apply lateral bias to obs copy cleanly (obs[7]=rel_x, obs[23]=lh1_x, obs[26]=lh2_x)
    if abs(lat_bias) > 1e-4:
        obs_mod = obs.copy()
        obs_mod[7] += lat_bias
        obs_mod[23] += lat_bias
        obs_mod[26] += lat_bias
    else:
        obs_mod = obs

    if cfg.get("short_horizon", False):
        act = teacher_short_horizon(
            env, obs_mod,
            lead_wps=cfg.get("lead_wps", 4),
            k_a=cfg.get("gain", 3.4),
            k_h=cfg.get("kh", 1.2),
            k_x=cfg.get("rx_gain", 0.40),
            k_d=cfg.get("kd", 0.14),
            use_ghost_ab=cfg.get("use_ghost_ab", True),
            match_speed=cfg.get("match_speed", False),
        )
        # Re-apply lat_bias directly on steering for short_horizon since it reads env.ghost_frames
        if abs(lat_bias) > 1e-4 and obs[54] >= 0.5:
            act[0] = float(np.clip(act[0] + lat_bias * 0.32, -1.0, 1.0))
    else:
        act = teacher_action(
            obs_mod,
            a1_w=cfg.get("a1_w", 0.65),
            gain=cfg.get("gain", 2.2),
            rx_gain=cfg.get("rx_gain", 0.28),
            kd=cfg.get("kd", 0.16),
            kh=cfg.get("kh", 1.6),
            use_lidar=cfg.get("use_lidar", False),
            use_ghost_ab=cfg.get("use_ghost_ab", True),
            match_speed=cfg.get("match_speed", False),
        )

    if steer_cap < 0.99:
        act[0] = float(np.clip(act[0], -steer_cap, steer_cap))
    if force_arms and obs[54] >= 0.5:
        act[2] = 1.0
    if force_brake and obs[54] >= 0.5:
        act[1] = 1.0
        act[2] = 1.0
    return act


def run_patched_teacher(env, cfg, patches, max_steps=12000, verbose=False):
    obs, info = env.reset()
    n_wps = len(env.ghost_frames) if env.ghost_frames else 1
    n_before = len(get_finishes())
    t0 = time.time()
    obs_list, act_list = [], []
    max_wp = 0
    for step in range(max_steps):
        act = compute_patched_action(env, obs, cfg, patches)
        obs_list.append(obs.copy())
        act_list.append(act.copy())
        obs, rew, term, trunc, info = env.step(act)
        wp = env.last_ghost_index
        if wp > max_wp:
            max_wp = wp
        if term or trunc:
            time.sleep(1.5)
            fins = get_finishes()
            new_fin = fins[n_before:] if len(fins) > n_before else []
            reason = info.get("termination_reason")
            t_fin = parse_finish_time(new_fin) if reason == "Finished" else None
            beat = any("BeatAuthor=True" in l for l in new_fin)
            ok = (reason == "Finished" or wp >= n_wps - 5)
            if verbose:
                print(f"  [RUN] Reason={reason} wp={wp}/{n_wps} (max={max_wp}) t={t_fin} beat={beat} wall={time.time()-t0:.1f}s", flush=True)
            return ok, beat, max_wp, n_wps, t_fin, reason, obs_list, act_list
    return False, False, max_wp, n_wps, None, "MaxSteps", obs_list, act_list


ALL_CAMPAIGN_TRACKS = (
    [f"EZ0{i}" for i in range(1, 7)]
    + [f"ea{i}" for i in range(1, 25)]
    + [f"eab{i}" for i in range(1, 7)]
    + [f"eac{i}" for i in range(1, 7)]
)


def solve_single_track(uid, no_launch=False, track_timeout=600.0):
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
        # 1. Zero-shot pure NN check
        beat, reason, wp, n_wps, _, _, fins = eval_pure_nn(env, model, label=f"{uid} INIT", verbose=False)
        init_t = parse_finish_time(fins) if reason == "Finished" else None
        if init_t is not None:
            best_nn_time = init_t
        if beat:
            return {"status": "BEATEN", "time": init_t, "author": author_time, "method": "zero_shot_nn"}
        if timed_out():
            return {"status": "NEEDS_TUNING", "time": best_nn_time, "author": author_time, "reason": "Finished" if best_nn_time else "timeout_10m"}

        # 2. Scan (ghost_choice, teacher_cfg) quickly (2 top configs x 4 ghosts) to leave maximum budget for patching
        ghost_choices = ["auto", "alt0", "primary", "alt3"]
        cfgs = [
            {"short_horizon": False, "a1_w": 0.65, "gain": 2.2, "kh": 1.6, "rx_gain": 0.28, "kd": 0.16, "use_ghost_ab": False, "match_speed": False},
            {"short_horizon": True,  "lead_wps": 4, "gain": 3.4, "kh": 1.2, "rx_gain": 0.40, "kd": 0.14, "use_ghost_ab": True,  "match_speed": True},
        ]

        best = None  # (score, g_choice, cfg, patches, ok, beat, obs_list, act_list, max_wp, n_wps, t_fin)
        best_fast_unfin = None  # Best unfinished run on a ghost whose own time < author_time - 0.5s
        for g_choice in ghost_choices:
            if timed_out():
                print(f"[TIMEOUT] {uid} hit {track_timeout:.0f}s budget during scan.", flush=True)
                break
            os.environ["ZEEP_GHOST_CHOICE"] = g_choice
            env.ghost_frames = None
            for ci, cfg in enumerate(cfgs):
                if timed_out():
                    break
                ok, t_beat, max_wp, n_wps, t_fin, reason, obs_l, act_l = run_patched_teacher(env, cfg, [], verbose=True)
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
                cand_tuple = (score, g_choice, cfg, [], ok, t_beat, obs_l, act_l, max_wp, n_wps, t_fin)
                if best is None or score > best[0]:
                    best = cand_tuple
                # Track best unfinished candidate on a genuinely Author-beating fast ghost (auto/alt0/primary)
                if not ok and g_choice in ("auto", "alt0", "primary") and gh_t < (author_time - 0.5):
                    if best_fast_unfin is None or prog > (best_fast_unfin[8] / max(1, best_fast_unfin[9])):
                        best_fast_unfin = cand_tuple
                if ok and t_beat:
                    print(f"[INSTANT WIN] {uid} teacher beat Author on {g_choice} cfg#{ci} ({t_fin}s vs {author_time:.3f}s)!", flush=True)
                    break
            if best and best[4] and best[5]:
                break

        if best is None:
            return {"status": "NEEDS_TUNING", "time": best_nn_time, "author": author_time, "reason": "Finished" if best_nn_time else "timeout_10m"}

        # 3. If best baseline didn't beat Author Time yet, patch the furthest Author-beating fast ghost!
        if best and best[4] and not best[5] and best_fast_unfin is not None:
            print(f"[SWITCH TO FAST GHOST] Best finish ({best[10]}s) didn't beat Author ({author_time:.3f}s). Patching fast ghost '{best_fast_unfin[1]}' from wp={best_fast_unfin[8]}/{best_fast_unfin[9]}...", flush=True)
            best = best_fast_unfin

        _, best_g, best_cfg, patches, ok, t_beat, obs_l, act_l, cur_wp, n_wps, t_fin = best
        os.environ["ZEEP_GHOST_CHOICE"] = best_g
        env.ghost_frames = None

        patch_iters = 0
        while not ok and patch_iters < 10 and not timed_out():
            patch_iters += 1
            c_wp = cur_wp
            print(f"[PATCH ITER {patch_iters}] {uid} ({best_g}) stuck at wp={c_wp}/{n_wps} ({deadline - time.time():.0f}s left). Trying local + pre-jump patches...", flush=True)
            candidates = [
                (max(0, c_wp - 35), min(n_wps - 1, c_wp + 5), "lat", -1.6),
                (max(0, c_wp - 35), min(n_wps - 1, c_wp + 5), "lat", +1.6),
                (max(0, c_wp - 35), min(n_wps - 1, c_wp + 5), "lat", -2.8),
                (max(0, c_wp - 35), min(n_wps - 1, c_wp + 5), "lat", +2.8),
                (max(0, c_wp - 35), max(0, c_wp - 8), "arms", 1.0),
                (max(0, c_wp - 35), max(0, c_wp - 8), "brake", 1.0),
                (max(0, c_wp - 30), min(n_wps - 1, c_wp + 5), "cap", 0.35),
                (max(0, c_wp - 70), max(0, c_wp - 25), "lat", -2.0),
                (max(0, c_wp - 70), max(0, c_wp - 25), "lat", +2.0),
                (max(0, c_wp - 70), max(0, c_wp - 25), "arms", 1.0),
                (max(0, c_wp - 70), max(0, c_wp - 25), "brake", 1.0),
            ]
            improved = False
            best_cand = None
            for cand in candidates:
                if timed_out():
                    print(f"  [TIMEOUT] {uid} reached {track_timeout:.0f}s limit during patching.", flush=True)
                    break
                trial_patches = patches + [cand]
                c_ok, c_beat, c_max_wp, _, c_tfin, c_reason, c_obs, c_act = run_patched_teacher(env, best_cfg, trial_patches, verbose=False)
                print(f"    patch {cand[2]}={cand[3]} [{cand[0]}..{cand[1]}] -> wp={c_max_wp}/{n_wps} ok={c_ok} beat={c_beat} t={c_tfin} ({c_reason})", flush=True)
                if c_ok or c_max_wp > cur_wp + 20:
                    if best_cand is None or (c_ok and c_beat) or (c_ok and not best_cand[0]) or (c_max_wp > best_cand[2] and not best_cand[0]):
                        best_cand = (c_ok, c_beat, c_max_wp, c_tfin, c_obs, c_act, trial_patches)
                    if c_ok and c_beat:
                        break
            if best_cand is not None:
                ok, t_beat, cur_wp, t_fin, obs_l, act_l, patches = best_cand
                improved = True
                print(f"  [PATCH ACCEPTED] {uid} advanced to wp={cur_wp}/{n_wps} (ok={ok}, beat={t_beat}, t={t_fin})", flush=True)
            if not improved:
                print(f"  [PATCH STOP] No local patch advanced past wp={c_wp}/{n_wps}.", flush=True)
                break

        if not ok or len(obs_l) < 50:
            return {"status": "NEEDS_TUNING", "time": best_nn_time, "author": author_time, "reason": "Finished" if best_nn_time else f"stuck_wp_{cur_wp}_{n_wps}"}

        # Trim final 5 frames
        if len(obs_l) > 20:
            obs_l = obs_l[:-5]
            act_l = act_l[:-5]

        # 4. Cosine-BC fine-tuning + clean refinement rounds + pure deterministic NN verification!
        finetune_bc(env, model, obs_l, act_l, epochs=220, lr=5e-4, augment=True)

        last_reason = None
        for r in range(3):
            if r > 0 and timed_out():
                print(f"[TIMEOUT] {uid} hit {track_timeout:.0f}s budget during verification.", flush=True)
                break
            beat, reason, wp, n_wps, nn_obs, nn_wps, fins = eval_pure_nn(env, model, label=f"{uid} VERIFY R{r}", verbose=False)
            last_reason = reason
            v_fin = parse_finish_time(fins)
            if v_fin is not None and reason == "Finished":
                if best_nn_time is None or v_fin < best_nn_time:
                    best_nn_time = v_fin
            if beat:
                return {"status": "BEATEN", "time": v_fin, "author": author_time, "method": f"patched_r{r}_{best_g}_p{len(patches)}"}
            if r < 2 and not timed_out():
                # Keep lateral augmentation active so R1/R2 never overfit and lose closed-loop stability
                finetune_bc(env, model, obs_l, act_l, epochs=140, lr=2.0e-4, augment=True)

        return {"status": "NEEDS_TUNING", "time": best_nn_time, "author": author_time, "reason": "Finished" if best_nn_time else last_reason}
    finally:
        os.environ["ZEEP_GHOST_CHOICE"] = "auto"
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tracks", nargs="*")
    parser.add_argument("--all", action="store_true", help="Run all 42 EZ + A + B + C maps")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-launch", action="store_true")
    parser.add_argument("--track-timeout", type=float, default=600.0, help="Max seconds per track before moving on (default 600s)")
    parser.add_argument("--loop", action="store_true", help="Keep cycling unbeaten tracks until ALL Author Times are beaten")
    args = parser.parse_args()

    track_list = ALL_CAMPAIGN_TRACKS if args.all or not args.tracks else args.tracks
    results = load_results()
    cycle = 0

    while True:
        cycle += 1
        unbeaten = [u for u in track_list if args.force or results.get(u, {}).get("status") != "BEATEN"]
        if not unbeaten:
            print("\n=== ALL TRACKS IN CAMPAIGN HAVE BEATEN AUTHOR TIME! ===", flush=True)
            break

        print(f"\n================ CAMPAIGN CYCLE #{cycle} ({len(track_list) - len(unbeaten)}/{len(track_list)} AT BROKEN) ================", flush=True)
        for uid in unbeaten:
            print(f"\n==================== AUTO-SOLVE {uid} (timeout={args.track_timeout:.0f}s) ====================", flush=True)
            prev = results.get(uid, {})
            prev_best_t = prev.get("time") if prev.get("reason") == "Finished" else None
            try:
                res = solve_single_track(uid, no_launch=args.no_launch, track_timeout=args.track_timeout)
            except Exception as e:
                print(f"[ERROR] {uid}: {e}", flush=True)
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
