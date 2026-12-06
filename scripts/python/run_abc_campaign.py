import argparse
import json
import os
import socket
import struct
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stable_baselines3 import PPO
from zeep_env import ZeepkistEnv
from beat_author import (
    MODEL_PATH,
    collect_teacher,
    eval_pure_nn,
    finetune_bc,
    teacher_action,
    teacher_short_horizon,
)

GAME_EXE = r"M:\SteamLibrary\steamapps\common\Zeepkist\Zeepkist.exe"
RESULTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "abc_results.json")


def load_results():
    if os.path.exists(RESULTS_PATH):
        with open(RESULTS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_results(res):
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)


def _show_zeepkist_window():
    """Finds UnityWndClass top-level window for Zeepkist and ensures it is visible at (40, 40, 960x540)."""
    try:
        import ctypes
        from ctypes import wintypes
        user32 = ctypes.windll.user32
        EnumWindowsProc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        def cb(hwnd, lparam):
            cls = ctypes.create_unicode_buffer(256)
            user32.GetClassNameW(hwnd, cls, 256)
            if cls.value == "UnityWndClass":
                user32.ShowWindow(hwnd, 5)  # SW_SHOW
                user32.MoveWindow(hwnd, 40, 40, 960, 540, True)
            return True
        user32.EnumWindows(EnumWindowsProc(cb), 0)
    except Exception:
        pass


def _send_udp_track_switch(uid, in_port=9091):
    """Sends a UDP command on port 9091 telling Plugin.cs to switch tracks in-game without restarting Zeepkist."""
    payload = json.dumps({"p": None, "t": 0.0, "rew": 0.0, "pause": False, "track": uid}).encode("utf-8")
    header = struct.pack("<fffBBi", 0.0, 0.0, 0.0, 0, 0, len(payload))
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.sendto(header + payload, ("127.0.0.1", in_port))
    finally:
        sock.close()


def _is_zeepkist_running():
    try:
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", "@(Get-Process -Name 'Zeepkist' -ErrorAction SilentlyContinue).Count"],
            stderr=subprocess.DEVNULL,
        ).decode().strip()
        return int(out) > 0 if out.isdigit() else False
    except Exception:
        return False


def _launch_visible_via_scheduled_task(uid):
    """Launches Zeepkist visibly in the user's interactive desktop session via the ZeepkistAiLauncher Scheduled Task."""
    repo_root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    track_file = os.path.join(repo_root, "scripts", "next_track.txt")
    with open(track_file, "w", encoding="utf-8") as f:
        f.write(uid.strip())
    print(f"[SCHED_LAUNCH] Launching Zeepkist visibly in Fullscreen for '{uid}' via Scheduled Task 'ZeepkistAiLauncher'...", flush=True)
    subprocess.run(
        ["powershell", "-NoProfile", "-Command", "Start-ScheduledTask -TaskName 'ZeepkistAiLauncher'"],
        check=True,
    )


def _wait_for_track_tcp(uid, wait_timeout=45.0, abort_if_process_dies=False):
    t0 = time.time()
    while time.time() - t0 < wait_timeout:
        time.sleep(1.2)
        if abort_if_process_dies and (time.time() - t0) > 4.0 and not _is_zeepkist_running():
            return None
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.settimeout(2.0)
            s.connect(("127.0.0.1", 9092))
            raw_len = s.recv(4)
            if len(raw_len) < 4:
                s.close()
                continue
            length = struct.unpack("<i", raw_len)[0]
            if length <= 0 or length > 50_000_000:
                s.close()
                continue
            buf = b""
            while len(buf) < length:
                chunk = s.recv(min(65536, length - len(buf)))
                if not chunk:
                    break
                buf += chunk
            s.close()
            if len(buf) == length:
                data = json.loads(buf.decode("utf-8"))
                lh = data.get("LevelHash", "")
                if lh.lower() == uid.lower() and len(data.get("Frames", [])) > 10:
                    print(f"[LAUNCH] '{uid}' ready in {time.time()-t0:.1f}s ({len(data['Frames'])} frames, Author={data.get('AuthorTime', 0):.3f}s)", flush=True)
                    time.sleep(1.0)
                    return float(data.get("AuthorTime", 0.0))
        except Exception:
            pass
    return None


def launch_track(uid, wait_timeout=55.0):
    if _is_zeepkist_running():
        print(f"[SWITCH] Zeepkist already running! Sending in-game UDP track switch to '{uid}'...", flush=True)
        _send_udp_track_switch(uid)
        time.sleep(2.5)
        at = _wait_for_track_tcp(uid, wait_timeout=30.0, abort_if_process_dies=True)
        if at is not None:
            return at
        print(f"[SWITCH FALLBACK] In-game switch to '{uid}' did not complete; relaunching visibly via Scheduled Task...", flush=True)

    _launch_visible_via_scheduled_task(uid)
    time.sleep(4.0)
    at = _wait_for_track_tcp(uid, wait_timeout=wait_timeout, abort_if_process_dies=False)
    if at is not None:
        return at
    raise RuntimeError(f"Timed out waiting for track '{uid}' on TCP 9092")


def parse_finish_time(fin_lines):
    for l in reversed(fin_lines):
        if "Time=" in l:
            try:
                part = l.split("Time=")[1].split("s")[0]
                return float(part)
            except Exception:
                pass
    return None


def solve_track(uid):
    author_time = launch_track(uid)
    os.environ["ZEEP_GHOST_CHOICE"] = "auto"
    env = ZeepkistEnv(instance_id=0)
    model = PPO.load(MODEL_PATH, device="cpu")

    try:
        # 1. Try existing pure deterministic NN first!
        beat, reason, wp, n_wps, _, _, fins = eval_pure_nn(env, model, label=f"{uid} INIT")
        if beat:
            t_fin = parse_finish_time(fins)
            return {"status": "BEATEN", "time": t_fin, "author": author_time, "method": "zero_shot_nn"}

        # 2. Try ghost choices (auto=Alt[1], primary=50%, alt3=80% safest) with Short-Horizon (loop/chicane-safe) + Stanley teachers
        ghost_choices = ["auto", "primary", "alt3"]
        teacher_configs = [
            {"short_horizon": True, "lead_wps": 4, "gain": 3.4, "kh": 1.2, "rx_gain": 0.40, "kd": 0.14, "use_ghost_ab": True, "match_speed": False},
            {"short_horizon": True, "lead_wps": 4, "gain": 3.4, "kh": 1.2, "rx_gain": 0.40, "kd": 0.14, "use_ghost_ab": True, "match_speed": True},
            {"short_horizon": True, "lead_wps": 6, "gain": 3.0, "kh": 0.9, "rx_gain": 0.35, "kd": 0.16, "use_ghost_ab": False, "match_speed": False},
        ]

        best_obs, best_act, best_cfg, best_ghost = None, None, None, "auto"
        for g_choice in ghost_choices:
            if os.environ.get("ZEEP_GHOST_CHOICE") != g_choice:
                os.environ["ZEEP_GHOST_CHOICE"] = g_choice
                env.ghost_frames = None
                print(f"[GHOST] Switching {uid} to ghost choice '{g_choice}'...", flush=True)
            for cfg in teacher_configs:
                ok, t_beat, obs_list, act_list, t_fins = collect_teacher(env, **cfg)
                if ok and t_beat:
                    best_obs, best_act, best_cfg, best_ghost = obs_list, act_list, cfg, g_choice
                    break
                elif ok and best_obs is None:
                    best_obs, best_act, best_cfg, best_ghost = obs_list, act_list, cfg, g_choice
            if best_obs is not None and t_beat:
                break

        if best_obs is None or len(best_obs) < 50:
            return {"status": "NEEDS_TUNING", "time": None, "author": author_time, "reason": "teacher_incomplete"}

        # Ensure env is on best_ghost for verification
        if os.environ.get("ZEEP_GHOST_CHOICE") != best_ghost:
            os.environ["ZEEP_GHOST_CHOICE"] = best_ghost
            env.ghost_frames = None

        # Trim final 5 post-finish frames
        if len(best_obs) > 20:
            best_obs = best_obs[:-5]
            best_act = best_act[:-5]

        # 3. Fine-tune BC on teacher rollout with cosine LR decay + up to 2 live DAgger rounds
        finetune_bc(env, model, best_obs, best_act, epochs=200, lr=5e-4, augment=True)

        last_time = None
        last_reason = None
        for r in range(3):
            beat, reason, wp, n_wps, nn_obs, _, fins = eval_pure_nn(env, model, label=f"{uid} VERIFY R{r}")
            last_reason = reason
            t_fin = parse_finish_time(fins)
            if t_fin is not None and reason == "Finished":
                last_time = t_fin
            if beat:
                return {"status": "BEATEN", "time": t_fin, "author": author_time, "method": f"dagger_r{r}_{best_ghost}"}
            if r < 2 and len(nn_obs) > 50:
                # Trim final 15 crashed frames if episode did not finish cleanly
                use_nn_obs = nn_obs[:-15] if (reason != "Finished" and len(nn_obs) > 30) else nn_obs
                if best_cfg.get("short_horizon", False):
                    dag_acts = [teacher_action(o, a1_w=0.88, gain=3.8, rx_gain=0.35, kd=0.14, kh=1.0, use_lidar=False, use_ghost_ab=best_cfg.get("use_ghost_ab", True), match_speed=best_cfg.get("match_speed", False)) for o in use_nn_obs]
                else:
                    dag_acts = [teacher_action(o, **best_cfg) for o in use_nn_obs]
                best_obs.extend(use_nn_obs)
                best_act.extend(dag_acts)
                finetune_bc(env, model, best_obs, best_act, epochs=100, lr=3e-4, augment=False)

        return {"status": "NEEDS_TUNING", "time": last_time, "author": author_time, "reason": last_reason}
    finally:
        os.environ["ZEEP_GHOST_CHOICE"] = "auto"
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tracks", nargs="+", help="Track UIDs e.g. ea1 ea2 ea3")
    parser.add_argument("--force", action="store_true", help="Re-run even if already BEATEN")
    args = parser.parse_args()

    results = load_results()
    for uid in args.tracks:
        if not args.force and results.get(uid, {}).get("status") == "BEATEN":
            print(f"[SKIP] {uid} already BEATEN ({results[uid]['time']:.3f}s vs {results[uid]['author']:.3f}s)", flush=True)
            continue
        print(f"\n==================== TRACK {uid} ====================", flush=True)
        try:
            res = solve_track(uid)
        except Exception as e:
            print(f"[ERROR] {uid}: {e}", flush=True)
            res = {"status": "ERROR", "error": str(e)}
        results[uid] = res
        save_results(results)
        print(f"[SUMMARY] {uid} -> {res}", flush=True)

    print("\n================ CAMPAIGN BATCH SUMMARY ================", flush=True)
    for uid in args.tracks:
        r = results.get(uid, {})
        print(f"  {uid:5s}: {r.get('status', 'UNKNOWN'):12s} | time={r.get('time')} | author={r.get('author')} | {r.get('method', r.get('reason', ''))}", flush=True)


if __name__ == "__main__":
    main()
