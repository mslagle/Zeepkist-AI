import argparse
import os
import shutil
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stable_baselines3 import PPO
from zeep_env import ZeepkistEnv

LOG_PATH = r"M:\SteamLibrary\steamapps\common\Zeepkist\BepInEx\LogOutput.log"
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "zeepkist_ai_model.zip")


def get_finishes():
    if not os.path.exists(LOG_PATH):
        return []
    with open(LOG_PATH, encoding="utf-8", errors="ignore") as f:
        return [l for l in f.read().splitlines() if "[AI_FINISH]" in l]


def teacher_steer(obs, a1_w=0.88, gain=4.2, rx_gain=0.35, rx_clip=0.65, kd=0.0, kh=0.0, use_lidar=True):
    rel_x = float(obs[7])
    lh1_x, lh1_z = float(obs[23]), max(float(obs[25]), 0.5)
    lh2_x, lh2_z = float(obs[26]), max(float(obs[28]), 0.5)
    lh3_x, lh3_z = float(obs[29]), max(float(obs[31]), 0.5)
    a1 = np.arctan2(lh1_x, lh1_z)
    a2 = np.arctan2(lh2_x, lh2_z)
    a3 = np.arctan2(lh3_x, lh3_z)
    a2_w = (1.0 - a1_w) * 0.75
    a3_w = (1.0 - a1_w) * 0.25
    yaw_rate = float(obs[4])
    # Exact heading alignment error from track_dir_local (obs[20:23]) for jump takeoff precision
    heading_err = np.arctan2(float(obs[20]), max(float(obs[22]), 0.1))
    steer = float(np.clip(
        (a1_w * a1 + a2_w * a2 + a3_w * a3) * gain
        + kh * heading_err
        + np.clip(rel_x * rx_gain, -rx_clip, rx_clip)
        - kd * yaw_rate,
        -1.0, 1.0
    ))
    if use_lidar:
        center_min = float(np.min(obs[39:42])) * 25.0
        if center_min < 7.0:
            safe_gap = float(obs[45])
            blend = np.clip((7.0 - center_min) / 5.0, 0.0, 0.75)
            steer = float(np.clip((1.0 - blend) * steer + blend * np.clip(safe_gap * 1.4, -1.0, 1.0), -1.0, 1.0))
    if obs[54] < 0.5:
        steer = 0.0
    return steer


def eval_pure_nn(env, model, label="PURE NN", max_steps=12000, verbose=True):
    policy = model.policy
    policy.set_training_mode(False)
    low = env.action_space.low
    high = env.action_space.high
    for attempt in range(2):
        obs, info = env.reset()
        n_wps = len(env.ghost_frames) if env.ghost_frames else 1
        n_before = len(get_finishes())
        t0 = time.time()
        last_wp = -50
        obs_list, wp_list = [], []
        with torch.inference_mode():
            for step in range(max_steps):
                x = torch.from_numpy(obs).unsqueeze(0)
                act = policy.action_net(policy.mlp_extractor.forward_actor(x)).squeeze(0).numpy()
                act = np.clip(act, low, high)
                obs_list.append(obs.copy())
                wp_list.append(env.last_ghost_index)
                obs, rew, term, trunc, info = env.step(act)
                wp = env.last_ghost_index
                if verbose and wp >= last_wp + max(30, n_wps // 12):
                    last_wp = wp
                    d = env.last_telemetry or {}
                    gh = env.ghost_frames[min(wp, n_wps - 1)] if env.ghost_frames else {'s': 0.0}
                    spd = d.get("Speed", 0.0) * 3.6
                    print(f"[{label}] wp={wp:3d}/{n_wps} spd={spd:5.1f}(gh={gh['s']:5.1f}) rx={float(obs[7]):+5.2f} gr={int(obs[54]>0.5)} act={act[0]:+.2f}", flush=True)
                if term or trunc:
                    if attempt == 0 and step <= 45:
                        time.sleep(0.5)
                        break
                    time.sleep(1.5)
                    fins = get_finishes()
                    new_fin = fins[n_before:] if len(fins) > n_before else []
                    reason = info.get("termination_reason")
                    beat = (reason == "Finished") and any("BeatAuthor=True" in l for l in new_fin)
                    print(f"[{label} DONE] Reason={reason} | wp={wp}/{n_wps} | steps={step} | wall={time.time()-t0:.1f}s | {new_fin[-1] if new_fin else 'NO_FINISH'}", flush=True)
                    return beat, reason, wp, n_wps, obs_list, wp_list, new_fin
            else:
                return False, "MaxSteps", env.last_ghost_index, n_wps, obs_list, wp_list, []
    return False, "StaleReset", 0, 1, [], [], []


def teacher_action(obs, a1_w=0.88, gain=4.2, rx_gain=0.35, rx_clip=0.65, kd=0.0, kh=0.0, use_lidar=True, use_ghost_ab=True, match_speed=False):
    st = teacher_steer(obs, a1_w=a1_w, gain=gain, rx_gain=rx_gain, rx_clip=rx_clip, kd=kd, kh=kh, use_lidar=use_lidar)
    if use_ghost_ab:
        # Obey ghost brake & arms-up flags (obs[15]=arms, obs[16]=brake)
        brk = 1.0 if obs[16] > 0.5 else 0.0
        arms = 1.0 if obs[15] > 0.5 else 0.0
    else:
        brk, arms = 0.0, 0.0
    if match_speed and obs[54] > 0.5:
        car_kmh = float(obs[6]) * 3.6
        gh_s = float(obs[14])
        # Some alt ghosts store speed in m/s (<60) while primary stores km/h
        gh_kmh = gh_s * 3.6 if (0.5 < gh_s < 55.0 and car_kmh > gh_s * 2.0) else gh_s
        if gh_kmh > 25.0:
            if car_kmh > gh_kmh + 14.0:
                brk = 1.0
                arms = 1.0
            elif car_kmh > gh_kmh + 6.0:
                arms = 1.0
    return np.array([st, brk, arms], dtype=np.float32)


def teacher_short_horizon(env, obs, lead_wps=4, k_a=3.2, k_h=1.2, k_x=0.35, k_d=0.14, use_ghost_ab=True, match_speed=False):
    """Short-horizon local-frame ghost tracker (wp+4 ~= 0.22s) that handles loops, wallrides, and chicanes without cutting corners."""
    if not env.ghost_frames or not env.last_telemetry:
        return teacher_action(obs, use_ghost_ab=use_ghost_ab, match_speed=match_speed)
    t = env.last_telemetry
    wp = env.last_ghost_index
    n_gf = len(env.ghost_frames)
    car_pos = np.array([t['Position']['x'], t['Position']['y'], t['Position']['z']], dtype=np.float32)
    car_quat = t['Rotation']

    idx1 = min(n_gf - 1, wp + lead_wps)
    idx2 = min(n_gf - 1, wp + lead_wps * 2)
    p1 = np.array(env.ghost_frames[idx1]['p'], dtype=np.float32)
    p2 = np.array(env.ghost_frames[idx2]['p'], dtype=np.float32)
    loc1 = env._rotate_to_local(p1 - car_pos, car_quat)
    loc2 = env._rotate_to_local(p2 - car_pos, car_quat)
    a1 = float(np.arctan2(loc1[0], max(float(loc1[2]), 0.5)))
    a2 = float(np.arctan2(loc2[0], max(float(loc2[2]), 0.5)))

    # Local yaw error from relative quaternion obs[10:14] = [x, y, z, w]
    qy, qw = float(obs[11]), float(obs[13])
    if qw < 0:
        qy, qw = -qy, -qw
    yaw_err = float(np.clip(2.0 * np.arctan2(qy, max(qw, 1e-4)), -1.2, 1.2))
    rel_x = float(obs[7])
    yaw_rate = float(obs[4])

    st = float(np.clip(
        (0.75 * a1 + 0.25 * a2) * k_a
        + k_h * yaw_err
        + np.clip(rel_x * k_x, -0.75, 0.75)
        - k_d * yaw_rate,
        -1.0, 1.0
    ))
    if obs[54] < 0.5:
        st = 0.0

    if use_ghost_ab:
        brk = 1.0 if obs[16] > 0.5 else 0.0
        arms = 1.0 if obs[15] > 0.5 else 0.0
    else:
        brk, arms = 0.0, 0.0

    if match_speed and obs[54] > 0.5:
        car_kmh = float(obs[6]) * 3.6
        gh_s = float(obs[14])
        gh_kmh = gh_s * 3.6 if (0.5 < gh_s < 55.0 and car_kmh > gh_s * 2.0) else gh_s
        if gh_kmh > 25.0:
            if car_kmh > gh_kmh + 12.0:
                brk, arms = 1.0, 1.0
            elif car_kmh > gh_kmh + 5.0:
                arms = 1.0
    return np.array([st, brk, arms], dtype=np.float32)


def collect_teacher(env, a1_w=0.88, gain=4.2, rx_gain=0.35, kd=0.0, kh=0.0, use_lidar=True, use_ghost_ab=True, match_speed=False, short_horizon=False, lead_wps=4, max_steps=12000):
    obs, info = env.reset()
    n_wps = len(env.ghost_frames) if env.ghost_frames else 1
    n_before = len(get_finishes())
    t0 = time.time()
    last_wp = -50
    obs_list, act_list = [], []
    for step in range(max_steps):
        if short_horizon:
            act = teacher_short_horizon(env, obs, lead_wps=lead_wps, k_a=gain, k_h=kh, k_x=rx_gain, k_d=kd, use_ghost_ab=use_ghost_ab, match_speed=match_speed)
        else:
            act = teacher_action(obs, a1_w=a1_w, gain=gain, rx_gain=rx_gain, kd=kd, kh=kh, use_lidar=use_lidar, use_ghost_ab=use_ghost_ab, match_speed=match_speed)
        st = float(act[0])
        obs_list.append(obs.copy())
        act_list.append(act.copy())
        obs, rew, term, trunc, info = env.step(act)
        wp = env.last_ghost_index
        if wp >= last_wp + max(30, n_wps // 12):
            last_wp = wp
            d = env.last_telemetry or {}
            gh = env.ghost_frames[min(wp, n_wps - 1)] if env.ghost_frames else {'s': 0.0}
            spd = d.get("Speed", 0.0) * 3.6
            print(f"[TEACHER] wp={wp:3d}/{n_wps} spd={spd:5.1f}(gh={gh['s']:5.1f}) rx={float(obs[7]):+5.2f} gr={int(obs[54]>0.5)} st={st:+.2f} b={int(act[1]>0.5)} a={int(act[2]>0.5)}", flush=True)
        if term or trunc:
            time.sleep(1.5)
            fins = get_finishes()
            new_fin = fins[n_before:] if len(fins) > n_before else []
            reason = info.get("termination_reason")
            beat = any("BeatAuthor=True" in l for l in new_fin)
            print(f"[TEACHER DONE] Reason={reason} | wp={wp}/{n_wps} | steps={step} | wall={time.time()-t0:.1f}s | {new_fin[-1] if new_fin else 'NO_FINISH'}", flush=True)
            return (reason == "Finished" or wp >= n_wps - 5), beat, obs_list, act_list, new_fin
    return False, False, obs_list, act_list, []


REPLAY_BUF_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bc_replay_buffer.npz")


def update_replay_buffer(uid, obs_list, act_list, max_per_track=240):
    """Stores evenly-sampled (obs, act) anchor frames for a solved/completed track so BC never forgets past tracks."""
    if not uid or len(obs_list) < 20:
        return
    try:
        idx = np.linspace(0, len(obs_list) - 1, min(max_per_track, len(obs_list)), dtype=int)
        o_sub = np.asarray([obs_list[i] for i in idx], dtype=np.float32)
        a_sub = np.asarray([act_list[i] for i in idx], dtype=np.float32)
        store = {}
        if os.path.exists(REPLAY_BUF_PATH):
            with np.load(REPLAY_BUF_PATH) as z:
                for k in z.files:
                    store[k] = z[k]
        store[f"{uid}__obs"] = o_sub
        store[f"{uid}__act"] = a_sub
        tmp_p = REPLAY_BUF_PATH + ".tmp.npz"
        np.savez_compressed(tmp_p, **store)
        os.replace(tmp_p, REPLAY_BUF_PATH)
    except Exception:
        pass


def load_replay_buffer(exclude_uid=None):
    """Loads multi-track replay anchors (excluding current track) for continual BC retention."""
    if not os.path.exists(REPLAY_BUF_PATH):
        return None, None
    try:
        obs_all, act_all = [], []
        with np.load(REPLAY_BUF_PATH) as z:
            uids = sorted({k[:-5] for k in z.files if k.endswith("__obs")})
            for u in uids:
                if u == exclude_uid:
                    continue
                if f"{u}__act" in z.files:
                    obs_all.append(z[f"{u}__obs"])
                    act_all.append(z[f"{u}__act"])
        if not obs_all:
            return None, None
        return np.concatenate(obs_all, axis=0), np.concatenate(act_all, axis=0)
    except Exception:
        return None, None


def finetune_bc(env, model, obs_list, act_list, epochs=120, lr=3.5e-4, augment=True, save_path=MODEL_PATH, replay_uid=None):
    env.set_physics_pause(True)
    # Use contention-free CPU for tiny [128,128] MLP BC: Windows WDDM throttles CUDA while Fullscreen Zeepkist renders 3D frames
    dev = torch.device("cpu")
    X = torch.tensor(np.array(obs_list, dtype=np.float32), device=dev)
    Y = torch.tensor(np.array(act_list, dtype=np.float32), device=dev)
    if augment:
        # Weight the exact teacher rollout 2x and add +/-0.22m recovery copies
        X_aug, Y_aug = [X, X], [Y, Y]
        for dx in (-0.22, 0.22):
            Xa = X.clone()
            Ya = Y.clone()
            Xa[:, 7] += dx
            Xa[:, 23] += dx
            Xa[:, 26] += dx
            Ya[:, 0] = torch.clamp(Ya[:, 0] + dx * 0.34, -1.0, 1.0)
            X_aug.append(Xa)
            Y_aug.append(Ya)
        X_all = torch.cat(X_aug, dim=0)
        Y_all = torch.cat(Y_aug, dim=0)
    else:
        X_all, Y_all = X, Y

    # Optional multi-track continual replay anchors (prevents catastrophic forgetting across 42 tracks)
    r_obs, r_act = load_replay_buffer(exclude_uid=replay_uid) if replay_uid else (None, None)
    X_rep = torch.tensor(r_obs, dtype=torch.float32, device=dev) if r_obs is not None else None
    Y_rep = torch.tensor(r_act, dtype=torch.float32, device=dev) if r_act is not None else None

    policy = model.policy
    policy.to(dev)
    # Direction-preserving Tanh desaturation: if hidden weights drifted huge over many tracks
    # (saturating >90% of Tanh units), uniformly rescale (weight, bias) together so every neuron's
    # learned decision hyperplane (w.x + b = 0) is 100% preserved while restoring active Tanh gradients.
    with torch.no_grad():
        for layer, cap in [(policy.mlp_extractor.policy_net[0], 0.12), (policy.mlp_extractor.policy_net[2], 0.14)]:
            mean_w = float(layer.weight.abs().mean())
            if mean_w > 0.45:
                s = cap / mean_w
                layer.weight.mul_(s)
                layer.bias.mul_(s)
                print(f"[BC] Rescaled saturated policy layer (mean|w| {mean_w:.3f} -> {cap:.3f}) to restore Tanh plasticity.", flush=True)
    policy.set_training_mode(True)
    N = len(X_all)
    bs = 512
    epochs_eff = epochs
    lr_eff = lr
    opt = torch.optim.AdamW(policy.parameters(), lr=lr_eff, weight_decay=1.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs_eff, eta_min=lr_eff * 0.03)
    t_bc = time.time()
    for ep in range(epochs_eff):
        perm = torch.randperm(N, device=dev)
        loss_acc = torch.zeros((), device=dev)
        n_batches = 0
        for i in range(0, N, bs):
            idx = perm[i:i + bs]
            xb, yb = X_all[idx], Y_all[idx]
            features = policy.extract_features(xb)
            latent_pi = policy.mlp_extractor.forward_actor(features)
            pred = policy.action_net(latent_pi)
            loss = F.mse_loss(pred[:, 0], yb[:, 0]) * 4.0 + F.mse_loss(pred[:, 1:], yb[:, 1:]) * 2.5
            if X_rep is not None and len(X_rep) >= 64:
                ridx = torch.randint(0, len(X_rep), (min(512, len(X_rep)),), device=dev)
                xr, yr = X_rep[ridx], Y_rep[ridx]
                pr = policy.action_net(policy.mlp_extractor.forward_actor(policy.extract_features(xr)))
                loss = loss + 0.03 * (F.mse_loss(pr[:, 0], yr[:, 0]) * 4.0 + F.mse_loss(pr[:, 1:], yr[:, 1:]) * 2.5)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_acc += loss.detach()
            n_batches += 1
        sched.step()
        if (ep + 1) % max(1, epochs_eff // 3) == 0:
            print(f"[BC:{dev.type}] Epoch {ep+1}/{epochs_eff} | loss={float(loss_acc.item()) / max(1, n_batches):.5f} ({time.time()-t_bc:.1f}s)", flush=True)
    policy.set_training_mode(False)
    policy.to("cpu")
    tmp_path = save_path + ".tmp.zip"
    for attempt in range(3):
        try:
            model.save(tmp_path)
            os.replace(tmp_path, save_path)
            break
        except Exception as e:
            time.sleep(0.5)
            if attempt == 2:
                model.save(save_path)
    env.set_physics_pause(False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-initial-eval", action="store_true")
    parser.add_argument("--a1-w", type=float, default=0.88)
    parser.add_argument("--gain", type=float, default=4.2)
    parser.add_argument("--rx-gain", type=float, default=0.35)
    parser.add_argument("--no-lidar", action="store_true")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--lr", type=float, default=3.5e-4)
    parser.add_argument("--dagger-rounds", type=int, default=2)
    args = parser.parse_args()

    env = ZeepkistEnv(instance_id=0)
    model = PPO.load(MODEL_PATH, device="cpu")

    # 1. Initial pure NN evaluation
    if not args.skip_initial_eval:
        beat, reason, wp, n_wps, _, _, _ = eval_pure_nn(env, model, label="INIT PURE NN")
        if beat:
            print("SUCCESS: Existing model already beats Author Time cleanly!", flush=True)
            env.close()
            return

    # 2. Teacher rollout + BC fine-tune
    ok, t_beat, obs_list, act_list, _ = collect_teacher(
        env, a1_w=args.a1_w, gain=args.gain, rx_gain=args.rx_gain, use_lidar=not args.no_lidar
    )
    if not ok or len(obs_list) < 50:
        print("TEACHER_INCOMPLETE: Track needs custom line/parameter tuning.", flush=True)
        env.close()
        sys.exit(2)

    # Trim final 5 frames if post-finish bounce
    if len(obs_list) > 20:
        obs_list = obs_list[:-5]
        act_list = act_list[:-5]

    finetune_bc(env, model, obs_list, act_list, epochs=args.epochs, lr=args.lr, augment=True)

    # 3. Verify pure NN + up to N live DAgger rounds if needed
    for r in range(args.dagger_rounds + 1):
        beat, reason, wp, n_wps, nn_obs, nn_wps, _ = eval_pure_nn(env, model, label=f"VERIFY R{r}")
        if beat:
            print(f"SUCCESS: Verified clean pure NN Author Time beat on round {r}!", flush=True)
            env.close()
            return
        if r < args.dagger_rounds and len(nn_obs) > 50:
            # Label NN-visited states with teacher steering and combine with original clean teacher rollout
            dag_acts = [np.array([teacher_steer(o, a1_w=args.a1_w, gain=args.gain, rx_gain=args.rx_gain, use_lidar=not args.no_lidar), 0.0, 0.0], dtype=np.float32) for o in nn_obs]
            obs_list.extend(nn_obs)
            act_list.extend(dag_acts)
            finetune_bc(env, model, obs_list, act_list, epochs=70, lr=2.5e-4, augment=False)

    print("FAILED: Did not beat Author Time cleanly after DAgger rounds.", flush=True)
    env.close()
    sys.exit(1)


if __name__ == "__main__":
    main()
