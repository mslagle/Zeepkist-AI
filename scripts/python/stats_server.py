import os
import re
import sys
import json
import time
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = 8080
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_FILEPATH = os.path.join(SCRIPT_DIR, "zeepkist_training.log")
ABC_RESULTS_PATH = os.path.join(SCRIPT_DIR, "abc_results.json")
ALL_GAME_TRACKS_PATH = os.path.join(SCRIPT_DIR, "all_game_tracks.json")
LIVE_HUD_PATH = os.path.join(SCRIPT_DIR, "live_hud.json")
BEPINEX_LOG_PATH = r"M:\SteamLibrary\steamapps\common\Zeepkist\BepInEx\LogOutput.log"
_PARSE_CACHE_LOCK = threading.Lock()
_PARSE_CACHE = {"key": None, "data": None}
_LIVE_HUD_LOCK = threading.Lock()
_LIVE_HUD_STATE = {
    "last_spawn_id": None,
    "spawn_wall_time": None,
    "frozen_time": 0.0,
    "last_track_uid": "Unknown",
    "last_track_name": "Unknown",
}

# Verified EZ campaign results (all 6 AT Broken by pure deterministic NN)
EZ_BASELINE_TRACKS = {
    "EZ01": {"name": "EZ-01", "author": 23.311, "time": 22.838, "status": "AT_BROKEN"},
    "EZ02": {"name": "EZ-02", "author": 33.718, "time": 33.623, "status": "AT_BROKEN"},
    "EZ03": {"name": "EZ-03", "author": 43.979, "time": 43.591, "status": "AT_BROKEN"},
    "EZ04": {"name": "EZ-04", "author": 47.512, "time": 46.896, "status": "AT_BROKEN"},
    "EZ05": {"name": "EZ-05", "author": 37.746, "time": 37.315, "status": "AT_BROKEN"},
    "EZ06": {"name": "EZ-06", "author": 27.660, "time": 26.463, "status": "AT_BROKEN"},
}


_GAME_TRACK_META = None


def _get_game_track_meta():
    global _GAME_TRACK_META
    if _GAME_TRACK_META is None:
        meta = {}
        if os.path.exists(ALL_GAME_TRACKS_PATH):
            try:
                with open(ALL_GAME_TRACKS_PATH, "r", encoding="utf-8") as f:
                    for item in json.load(f):
                        uid = str(item.get("uid", "")).strip()
                        if uid:
                            nm = str(item.get("name", uid)).replace("Level ", "").strip()
                            meta[uid] = {"name": nm, "author": item.get("author")}
            except Exception:
                pass
        _GAME_TRACK_META = meta
    return _GAME_TRACK_META


def _format_track_name(uid):
    u = str(uid or "").strip()
    meta = _get_game_track_meta()
    if u in meta:
        return meta[u]["name"]
    m = re.match(r"^EZ0*(\d+)$", u, re.IGNORECASE)
    if m:
        return f"EZ-{int(m.group(1)):02d}"
    m = re.match(r"^ea(\d+)$", u, re.IGNORECASE)
    if m:
        return f"A-{int(m.group(1)):02d}"
    m = re.match(r"^eab(\d+)$", u, re.IGNORECASE)
    if m:
        return f"B-{int(m.group(1)):02d}"
    m = re.match(r"^eac(\d+)$", u, re.IGNORECASE)
    if m:
        return f"C-{int(m.group(1)):02d}"
    return u


def parse_track_progress():
    """
    Aggregates verified track completion & Author Time status strictly from actual
    pure-NN races (never teacher/scripted/simulated rollouts):
      1. Verified EZ01-EZ06 baseline (pure deterministic NN finishes)
      2. scripts/python/abc_results.json (only entries verified by eval_pure_nn)
    Each track has status in: 'AT Broken', 'Completed', or 'Not Completed'.
    """
    tracks = {}
    order_counter = 0

    def upsert(uid, time_val=None, author_val=None, state=None, bump_recent=False):
        nonlocal order_counter
        key = uid.strip()
        if not key:
            return
        cur = tracks.get(key, {
            "uid": key,
            "name": _format_track_name(key),
            "status": "Not Completed",
            "status_key": "not_completed",
            "best_time": None,
            "author_time": None,
            "recent_order": 0,
        })
        if author_val is not None and author_val > 0:
            cur["author_time"] = round(float(author_val), 3)
        if time_val is not None and time_val > 0:
            t_r = round(float(time_val), 3)
            if cur["best_time"] is None or t_r < cur["best_time"]:
                cur["best_time"] = t_r

        # Rank: AT Broken > Completed > Not Completed
        rank = {"not_completed": 0, "completed": 1, "at_broken": 2}
        new_key = cur["status_key"]
        if state == "AT_BROKEN":
            new_key = "at_broken"
        elif state == "COMPLETED" and rank[new_key] < 1:
            new_key = "completed"

        label_map = {
            "at_broken": "AT Broken",
            "completed": "Completed",
            "not_completed": "Not Completed",
        }
        cur["status_key"] = new_key
        cur["status"] = label_map[new_key]
        if bump_recent:
            order_counter += 1
            cur["recent_order"] = order_counter
        tracks[key] = cur

    # Seed all 120 official Adventure tracks from all_game_tracks.json first
    for uid, meta in _get_game_track_meta().items():
        upsert(uid, time_val=None, author_val=meta.get("author"), state="NOT_COMPLETED", bump_recent=False)

    # Load abc_results.json (strictly verified pure-NN race outcomes across all tracks)
    if os.path.exists(ABC_RESULTS_PATH):
        try:
            with open(ABC_RESULTS_PATH, "r", encoding="utf-8") as f:
                abc = json.load(f)
            for uid, info in abc.items():
                if not isinstance(info, dict):
                    continue
                st = info.get("status", "")
                t_val = info.get("time")
                a_val = info.get("author")
                reason = info.get("reason", "")
                if st == "BEATEN" and t_val is not None:
                    upsert(uid, time_val=t_val, author_val=a_val, state="AT_BROKEN", bump_recent=True)
                elif reason == "Finished" and t_val is not None:
                    upsert(uid, time_val=t_val, author_val=a_val, state="COMPLETED", bump_recent=True)
                else:
                    upsert(uid, time_val=None, author_val=a_val, state="NOT_COMPLETED", bump_recent=False)
        except Exception:
            pass

    # Sort: most recently completed / AT broken first, then AT Broken, Completed, Not Completed
    rank_sort = {"at_broken": 2, "completed": 1, "not_completed": 0}
    track_list = sorted(
        tracks.values(),
        key=lambda x: (x["recent_order"] > 0, x["recent_order"], rank_sort[x["status_key"]], x["name"]),
        reverse=True,
    )
    summary = {
        "at_broken": sum(1 for t in track_list if t["status_key"] == "at_broken"),
        "completed": sum(1 for t in track_list if t["status_key"] == "completed"),
        "not_completed": sum(1 for t in track_list if t["status_key"] == "not_completed"),
        "total": len(track_list),
    }
    return {"tracks": track_list, "summary": summary}


def _lookup_author_time(uid):
    if not uid:
        return None
    meta = _get_game_track_meta()
    if uid in meta and meta[uid].get("author"):
        return round(float(meta[uid]["author"]), 3)
    if not os.path.exists(ABC_RESULTS_PATH):
        return None
    try:
        with open(ABC_RESULTS_PATH, "r", encoding="utf-8") as f:
            abc = json.load(f)
        for k, v in abc.items():
            if k.lower() == uid.lower() and isinstance(v, dict) and v.get("author"):
                return round(float(v["author"]), 3)
    except Exception:
        pass
    return None


def get_live_hud():
    """
    Returns live race HUD telemetry for the HTML dashboard & OBS HUD overlay.
    Primary source: scripts/python/live_hud.json (written at ~10 Hz by zeep_env.py).
    Fallback source: tail of BepInEx/LogOutput.log + abc_results.json (works even
    without restarting running scripts or Zeepkist).
    """
    now = time.time()

    # 1. Fresh live_hud.json from zeep_env.py
    if os.path.exists(LIVE_HUD_PATH):
        try:
            with open(LIVE_HUD_PATH, "r", encoding="utf-8") as f:
                d = json.load(f)
            if isinstance(d, dict) and (now - float(d.get("updated_at", 0.0))) < 5.0:
                uid = d.get("track_uid", "Unknown")
                d["track_name"] = _format_track_name(uid)
                if not d.get("author_time"):
                    d["author_time"] = _lookup_author_time(uid)
                return d
        except Exception:
            pass

    # 2. Live fallback from BepInEx/LogOutput.log
    uid = _LIVE_HUD_STATE["last_track_uid"]
    track_name = _LIVE_HUD_STATE["last_track_name"]
    author_time = None
    status = "STANDBY"
    race_time = 0.0
    last_reason = "None"
    beat_author = False
    steer = 0.0
    brake = 0.0
    arms = 0.0
    tries = 0

    if os.path.exists(BEPINEX_LOG_PATH):
        try:
            file_size = os.path.getsize(BEPINEX_LOG_PATH)
            read_len = min(file_size, 524288)
            with open(BEPINEX_LOG_PATH, "rb") as fb:
                fb.seek(max(0, file_size - read_len))
                tail = fb.read().decode("utf-8", errors="ignore")

            lines = tail.splitlines()

            # Track latest resolved level
            re_level = re.compile(r"\[AI_AUTO\] Resolved level '([^']+)' \(UID: ([^)]+)\)")
            re_spawn = re.compile(r"PlayerSpawned \(Spawn #(\d+)\)")
            re_finish = re.compile(r"\[AI_FINISH\] Level=(\S+) Time=([\d.]+)s AuthorTime=([\d.]+)s BeatAuthor=(True|False)")
            re_term = re.compile(r"Immediate termination triggered: (.+)$")
            re_input = re.compile(r"Recv Input: Steer=([-+]?[\d.]+), Brake=([-+]?[\d.]+), Arms=([-+]?[\d.]+)")

            last_event = None
            last_spawn_id = None
            last_finish_time = None
            last_finish_at = None

            for line in lines:
                m_lvl = re_level.search(line)
                if m_lvl:
                    new_uid = m_lvl.group(2).strip()
                    if new_uid != uid:
                        tries = 0
                    uid = new_uid
                    track_name = _format_track_name(uid)
                    last_finish_time = None
                    last_finish_at = None
                m_sp = re_spawn.search(line)
                if m_sp:
                    sp_id = int(m_sp.group(1))
                    if sp_id != last_spawn_id:
                        tries += 1
                    last_spawn_id = sp_id
                    last_event = "SPAWN"
                    last_reason = "None"
                    beat_author = False
                m_fin = re_finish.search(line)
                if m_fin:
                    uid = m_fin.group(1).strip()
                    track_name = _format_track_name(uid)
                    last_finish_time = float(m_fin.group(2))
                    last_finish_at = float(m_fin.group(3))
                    beat_author = (m_fin.group(4) == "True")
                    last_event = "FINISH"
                    last_reason = "Finished"
                m_term = re_term.search(line)
                if m_term:
                    last_event = "CRASH"
                    last_reason = m_term.group(1).strip()
                m_inp = re_input.search(line)
                if m_inp:
                    steer = float(m_inp.group(1))
                    brake = float(m_inp.group(2))
                    arms = float(m_inp.group(3))

            with _LIVE_HUD_LOCK:
                if uid and uid != "Unknown":
                    _LIVE_HUD_STATE["last_track_uid"] = uid
                    _LIVE_HUD_STATE["last_track_name"] = track_name
                if last_spawn_id is not None and last_spawn_id != _LIVE_HUD_STATE["last_spawn_id"]:
                    _LIVE_HUD_STATE["last_spawn_id"] = last_spawn_id
                    _LIVE_HUD_STATE["spawn_wall_time"] = now
                    _LIVE_HUD_STATE["frozen_time"] = 0.0

                if last_event == "FINISH" and last_finish_time is not None:
                    status = "AT BROKEN" if beat_author else "FINISHED"
                    race_time = last_finish_time
                    _LIVE_HUD_STATE["frozen_time"] = last_finish_time
                elif last_event == "CRASH":
                    status = "CRASHED"
                    if _LIVE_HUD_STATE["frozen_time"] == 0.0 and _LIVE_HUD_STATE["spawn_wall_time"] is not None:
                        _LIVE_HUD_STATE["frozen_time"] = max(0.0, now - _LIVE_HUD_STATE["spawn_wall_time"])
                    race_time = _LIVE_HUD_STATE["frozen_time"]
                elif last_event == "SPAWN" and _LIVE_HUD_STATE["spawn_wall_time"] is not None:
                    status = "RACING"
                    race_time = max(0.0, now - _LIVE_HUD_STATE["spawn_wall_time"])
                else:
                    status = "STANDBY"

            author_time = last_finish_at if (last_finish_at and last_finish_at > 0) else _lookup_author_time(uid)
        except Exception:
            pass

    return {
        "updated_at": now,
        "track_uid": uid,
        "track_name": track_name,
        "race_time": round(float(race_time), 3),
        "author_time": author_time,
        "speed": None,
        "reward": None,
        "steer": round(float(steer), 3),
        "brake": round(float(brake), 3),
        "arms": round(float(arms), 3),
        "is_spawned": status == "RACING",
        "status": status,
        "tries": int(tries),
        "last_reason": last_reason,
        "wp": 0,
        "total_wps": 0,
        "source": "bepinex_log"
    }

def get_log_file():
    candidates = [
        os.path.join(SCRIPT_DIR, "zeepkist_training.log"),
        os.path.join(SCRIPT_DIR, "..", "zeepkist_training.log"),
        os.path.join(SCRIPT_DIR, "..", "..", "zeepkist_training.log"),
        "zeepkist_training.log"
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return os.path.join(SCRIPT_DIR, "zeepkist_training.log")

def get_time_file():
    candidates = [
        os.path.join(SCRIPT_DIR, "zeepkist_total_time.txt"),
        os.path.join(SCRIPT_DIR, "..", "zeepkist_total_time.txt"),
        os.path.join(SCRIPT_DIR, "..", "..", "zeepkist_total_time.txt"),
        "zeepkist_total_time.txt"
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return os.path.join(SCRIPT_DIR, "zeepkist_total_time.txt")

def parse_logs(log_filepath=None):
    if log_filepath is None or not os.path.exists(log_filepath):
        log_filepath = get_log_file()
        
    history = []
    current_entry = {}
    recent_resets = []
    reset_counts = {"crashed": 0, "stuck": 0, "finished": 0, "total": 0}
    total_training_time = 0.0
    
    # Try reading the last saved time as starting point
    time_filepath = get_time_file()
    if os.path.exists(time_filepath):
        try:
            with open(time_filepath, "r") as tf:
                total_training_time = float(tf.read().strip())
        except:
            pass

    if not os.path.exists(log_filepath):
        return {
            "history": [],
            "reset_stats": reset_counts,
            "recent_resets": [],
            "total_training_time": total_training_time
        }

    try:
        log_stat = os.stat(log_filepath)
        time_mtime = os.path.getmtime(time_filepath) if os.path.exists(time_filepath) else 0.0
        cache_key = (log_filepath, log_stat.st_mtime_ns, log_stat.st_size, time_mtime)
        with _PARSE_CACHE_LOCK:
            if _PARSE_CACHE["key"] == cache_key and _PARSE_CACHE["data"] is not None:
                return _PARSE_CACHE["data"]
    except OSError:
        cache_key = None

    reset_pattern = re.compile(r"\[RESET\] Reason: (.+?) \| (?:Ep|Final) Reward: ([-+]?\d*\.?\d+(?:e[-+]?\d+)?)")
    status_pattern = re.compile(r"\[STATUS\] Time: (\d+)s")
    update_pattern = re.compile(r"BRAIN UPDATE #(\d+)")

    try:
        with open(log_filepath, "rb") as fb:
            raw = fb.read()

        # Scope to the most recent training session so older runs with larger
        # total_timesteps cannot overshadow the active session.
        session_idx = raw.rfind(b"Training Session Started")
        if session_idx != -1:
            text = raw[session_idx:].decode("utf-8", errors="ignore")
        else:
            text = raw.decode("utf-8", errors="ignore")

        last_reset_line = None
        last_seen_update = 0

        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue

            # Track PPO update count if logged outside SB3's table
            upd_match = update_pattern.search(line)
            if upd_match:
                try:
                    last_seen_update = max(last_seen_update, int(upd_match.group(1)))
                except ValueError:
                    pass
                continue

            # Check for status lines (periodic updates)
            status_match = status_pattern.search(line)
            if status_match:
                try:
                    total_training_time = float(status_match.group(1))
                except ValueError:
                    pass
                continue

            # Check for resets (deduplicate immediate duplicate lines caused by stdout + file log)
            reset_match = reset_pattern.search(line)
            if reset_match:
                if line == last_reset_line:
                    last_reset_line = None
                    continue
                last_reset_line = line

                reason = reset_match.group(1)
                try:
                    reward = float(reset_match.group(2))
                except ValueError:
                    reward = 0.0

                reason_lower = reason.lower()
                category = "other"
                if "crash" in reason_lower or "wheel" in reason_lower:
                    category = "crashed"
                    reset_counts["crashed"] += 1
                elif "stuck" in reason_lower:
                    category = "stuck"
                    reset_counts["stuck"] += 1
                elif "finish" in reason_lower:
                    category = "finished"
                    reset_counts["finished"] += 1

                reset_counts["total"] += 1
                recent_resets.append({
                    "reason": reason,
                    "reward": reward,
                    "category": category
                })
                continue
            else:
                last_reset_line = None

            # Check for table boundaries or start of a block
            is_boundary = (all(c == '-' for c in line) and len(line) > 5) or (all(c == '=' for c in line) and len(line) > 5)

            if is_boundary:
                if current_entry and "total_timesteps" in current_entry:
                    if "iterations" not in current_entry and last_seen_update > 0:
                        current_entry["iterations"] = str(last_seen_update)
                    history.append(current_entry)
                    current_entry = {}
                continue

            if line.startswith("|") and line.endswith("|"):
                parts = [p.strip() for p in line.split("|") if p.strip()]
                if len(parts) == 2:
                    key = parts[0]
                    val = parts[1]
                    if key.endswith("/") or not val:
                        continue
                    current_entry[key] = val
            else:
                if current_entry and "total_timesteps" in current_entry:
                    if "iterations" not in current_entry and last_seen_update > 0:
                        current_entry["iterations"] = str(last_seen_update)
                    history.append(current_entry)
                    current_entry = {}

        if current_entry and "total_timesteps" in current_entry:
            if "iterations" not in current_entry and last_seen_update > 0:
                current_entry["iterations"] = str(last_seen_update)
            history.append(current_entry)
    except Exception as e:
        print(f"Error reading log file: {e}")

    # Carry forward diagnostic metrics from PPO update blocks so intermediate
    # TelemetryDashboardCallback blocks don't reset them back to 0.
    last_diag = {
        "iteration": 0,
        "approx_kl": 0.0,
        "entropy_loss": 0.0,
        "explained_variance": 0.0,
        "learning_rate": 0.0,
        "loss": 0.0,
        "value_loss": 0.0,
    }

    processed_history = []
    for entry in history:
        try:
            if "iterations" in entry or "episodes" in entry:
                last_diag["iteration"] = int(entry.get("iterations", entry.get("episodes", last_diag["iteration"])))

            rew = float(entry.get("ep_rew_mean", 0.0))
            length = float(entry.get("ep_len_mean", 0.0))
            fps = float(entry.get("fps", 0.0))
            timesteps = int(entry.get("total_timesteps", 0))
            elapsed = int(entry.get("time_elapsed", 0))

            if "approx_kl" in entry:
                try: last_diag["approx_kl"] = float(entry["approx_kl"])
                except ValueError: pass
            if "entropy_loss" in entry or "ent_coef" in entry:
                try: last_diag["entropy_loss"] = float(entry.get("entropy_loss", entry.get("ent_coef")))
                except (ValueError, TypeError): pass
            if "explained_variance" in entry:
                try: last_diag["explained_variance"] = float(entry["explained_variance"])
                except ValueError: pass
            if "learning_rate" in entry:
                try: last_diag["learning_rate"] = float(entry["learning_rate"])
                except ValueError: pass
            if "loss" in entry or "actor_loss" in entry:
                try: last_diag["loss"] = float(entry.get("loss", entry.get("actor_loss")))
                except (ValueError, TypeError): pass
            if "value_loss" in entry or "critic_loss" in entry:
                try: last_diag["value_loss"] = float(entry.get("value_loss", entry.get("critic_loss")))
                except (ValueError, TypeError): pass

            processed_history.append({
                "iteration": last_diag["iteration"],
                "ep_rew_mean": rew,
                "ep_len_mean": length,
                "fps": fps,
                "total_timesteps": timesteps,
                "time_elapsed": elapsed,
                "approx_kl": last_diag["approx_kl"],
                "entropy_loss": last_diag["entropy_loss"],
                "explained_variance": last_diag["explained_variance"],
                "learning_rate": last_diag["learning_rate"],
                "loss": last_diag["loss"],
                "value_loss": last_diag["value_loss"]
            })
        except (ValueError, TypeError):
            pass

    # De-duplicate entries by total_timesteps while preserving chronological order
    unique_history = {}
    for entry in processed_history:
        unique_history[entry["total_timesteps"]] = entry

    ordered_history = list(unique_history.values())

    # Downsample chart history if very long, always keeping the latest point
    max_points = 400
    if len(ordered_history) > max_points:
        step = len(ordered_history) / max_points
        sampled = [ordered_history[int(i * step)] for i in range(max_points - 1)]
        sampled.append(ordered_history[-1])
        ordered_history = sampled

    formatted_recent_resets = list(reversed(recent_resets[-10:]))

    result = {
        "history": ordered_history,
        "reset_stats": reset_counts,
        "recent_resets": formatted_recent_resets,
        "total_training_time": total_training_time
    }

    if cache_key is not None:
        with _PARSE_CACHE_LOCK:
            _PARSE_CACHE["key"] = cache_key
            _PARSE_CACHE["data"] = result

    return result

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Zeepkist AI - Telemetry Dashboard</title>
    <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&family=JetBrains+Mono:wght@400;700&display=swap" rel="stylesheet">
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        :root {
            --bg-color: #060608;
            --card-bg: rgba(16, 16, 22, 0.65);
            --card-border: rgba(255, 255, 255, 0.06);
            --text-primary: #ffffff;
            --text-secondary: rgba(255, 255, 255, 0.45);
            --accent-purple: #a855f7;
            --accent-purple-glow: rgba(168, 85, 247, 0.35);
            --accent-green: #10b981;
            --accent-red: #ef4444;
            --accent-amber: #f59e0b;
            --accent-blue: #0ea5e9;
        }

        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }

        body {
            font-family: 'Outfit', sans-serif;
            background-color: var(--bg-color);
            color: var(--text-primary);
            min-height: 100vh;
            display: flex;
            flex-direction: column;
            overflow-x: hidden;
            transition: background 0.3s ease;
        }

        /* Glassmorphism card */
        .glass-card {
            background: var(--card-bg);
            border: 1px solid var(--card-border);
            backdrop-filter: blur(16px);
            border-radius: 16px;
            padding: 24px;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.5);
            position: relative;
            overflow: hidden;
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        }

        .glass-card::before {
            content: '';
            position: absolute;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            background: linear-gradient(135deg, rgba(255, 255, 255, 0.02) 0%, transparent 100%);
            pointer-events: none;
        }

        header {
            width: 100%;
            max-width: 1500px;
            margin: 0 auto;
            padding: 32px 24px 16px 24px;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }

        .logo-section h1 {
            font-weight: 800;
            font-size: 26px;
            letter-spacing: -0.5px;
            background: linear-gradient(to right, #ffffff, var(--accent-purple));
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            display: flex;
            align-items: center;
            gap: 10px;
        }

        .logo-section p {
            font-size: 13px;
            color: var(--text-secondary);
            margin-top: 4px;
        }

        .status-badge {
            display: flex;
            align-items: center;
            gap: 8px;
            padding: 8px 16px;
            border-radius: 9999px;
            font-size: 12px;
            font-weight: 600;
            letter-spacing: 0.5px;
            text-transform: uppercase;
            background: rgba(255, 255, 255, 0.03);
            border: 1px solid var(--card-border);
        }

        .status-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background-color: var(--text-secondary);
            display: inline-block;
        }

        .status-badge.live .status-dot {
            background-color: var(--accent-green);
            box-shadow: 0 0 12px var(--accent-green);
            animation: pulse 1.5s infinite;
        }

        .status-badge.idle .status-dot {
            background-color: var(--accent-amber);
            box-shadow: 0 0 12px var(--accent-amber);
        }

        main {
            width: 100%;
            max-width: 1500px;
            margin: 0 auto;
            padding: 16px 24px 40px 24px;
            flex-grow: 1;
        }

        /* Dual column layout */
        .dashboard-container {
            display: grid;
            grid-template-columns: 3fr 1fr;
            gap: 24px;
            width: 100%;
        }

        @media (max-width: 1100px) {
            .dashboard-container {
                grid-template-columns: 1fr;
            }
        }

        .main-column {
            display: flex;
            flex-direction: column;
            gap: 24px;
        }

        .side-column {
            display: flex;
            flex-direction: column;
            gap: 24px;
        }

        /* Metrics grid */
        .metrics-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 20px;
        }

        .metric-card.primary {
            grid-column: span 2;
            border: 1px solid rgba(168, 85, 247, 0.35);
            box-shadow: 0 10px 40px rgba(168, 85, 247, 0.12);
        }

        @media (max-width: 768px) {
            .metric-card.primary {
                grid-column: span 1;
            }
        }

        .metric-label {
            font-size: 11px;
            font-weight: 700;
            color: var(--text-secondary);
            text-transform: uppercase;
            letter-spacing: 0.8px;
            margin-bottom: 6px;
        }

        .metric-value {
            font-size: 34px;
            font-weight: 800;
            line-height: 1.1;
            letter-spacing: -0.8px;
            font-family: 'Outfit', sans-serif;
            transition: color 0.3s ease;
        }

        .metric-card.primary .metric-value {
            font-size: 46px;
            background: linear-gradient(135deg, #ffffff, var(--accent-purple));
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .metric-trend {
            display: flex;
            align-items: center;
            gap: 4px;
            font-size: 12px;
            margin-top: 10px;
            font-weight: 600;
        }

        .trend-up { color: var(--accent-green); }
        .trend-down { color: var(--accent-red); }
        .trend-neutral { color: var(--text-secondary); }

        /* Chart card */
        .chart-container {
            height: 380px;
            position: relative;
            margin-top: 16px;
        }

        /* Sidebar components */
        .panel-title {
            font-size: 13px;
            font-weight: 700;
            letter-spacing: 1px;
            text-transform: uppercase;
            color: var(--text-primary);
            border-left: 3px solid var(--accent-purple);
            padding-left: 8px;
            margin-bottom: 16px;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }

        .diag-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 10px 0;
            border-bottom: 1px solid rgba(255, 255, 255, 0.03);
            font-size: 13px;
        }

        .diag-row:last-child {
            border-bottom: none;
        }

        .diag-name {
            color: var(--text-secondary);
            font-weight: 500;
        }

        .diag-val {
            font-family: 'JetBrains Mono', monospace;
            font-weight: 700;
            color: var(--text-primary);
        }

        /* Progress bars */
        .progress-section {
            margin-top: 12px;
        }

        .progress-row {
            margin-bottom: 12px;
        }

        .progress-header {
            display: flex;
            justify-content: space-between;
            font-size: 12px;
            font-weight: 600;
            margin-bottom: 4px;
        }

        .progress-bar-bg {
            width: 100%;
            height: 6px;
            background: rgba(255, 255, 255, 0.05);
            border-radius: 3px;
            overflow: hidden;
        }

        .progress-bar-fill {
            height: 100%;
            border-radius: 3px;
            transition: width 0.5s ease-out;
        }

        .progress-bar-fill.crash { background-color: var(--accent-red); }
        .progress-bar-fill.stuck { background-color: var(--accent-amber); }
        .progress-bar-fill.finish { background-color: var(--accent-green); }

        /* Incident Feed */
        .runs-feed {
            display: flex;
            flex-direction: column;
            gap: 8px;
            max-height: 250px;
            overflow-y: auto;
            padding-right: 4px;
        }

        .run-feed-item {
            display: flex;
            justify-content: space-between;
            align-items: center;
            background: rgba(255, 255, 255, 0.02);
            border-radius: 8px;
            padding: 8px 12px;
            font-size: 12px;
            border-left: 3px solid var(--text-secondary);
        }

        .run-feed-item.crashed { border-left-color: var(--accent-red); }
        .run-feed-item.stuck { border-left-color: var(--accent-amber); }
        .run-feed-item.finished { border-left-color: var(--accent-green); }

        .run-info {
            display: flex;
            flex-direction: column;
            gap: 2px;
        }

        .run-reason {
            font-weight: 600;
            color: var(--text-primary);
            max-width: 150px;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }

        .run-cat {
            font-size: 10px;
            font-weight: 800;
            letter-spacing: 0.5px;
            text-transform: uppercase;
        }

        .run-feed-item.crashed .run-cat { color: var(--accent-red); }
        .run-feed-item.stuck .run-cat { color: var(--accent-amber); }
        .run-feed-item.finished .run-cat { color: var(--accent-green); }
        .run-feed-item.other .run-cat { color: var(--accent-purple); }

        .run-reward {
            font-family: 'JetBrains Mono', monospace;
            font-weight: 700;
        }

        /* Stream modes */
        body.stream-mode {
            background: transparent !important;
            min-height: auto;
            overflow: hidden;
        }

        body.stream-mode header,
        body.stream-mode footer,
        body.stream-mode .stream-hide {
            display: none !important;
        }

        body.stream-mode main {
            padding: 0;
            max-width: none;
            margin: 0;
        }

        body.stream-mode .glass-card {
            background: rgba(8, 8, 12, 0.9);
            border: 1px solid rgba(255, 255, 255, 0.08);
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.65);
        }

        /* Layout visibility */
        .stream-layout-bar,
        .stream-layout-incidents,
        .stream-layout-diagnostics,
        .stream-layout-tracks,
        .stream-layout-hud {
            display: none;
        }

        body.stream-mode.layout-tracks .stream-layout-tracks {
            display: flex;
            flex-direction: column;
            gap: 12px;
            width: 380px;
        }

        body.stream-mode.layout-tracks .dashboard-container {
            display: none !important;
        }

        body.stream-mode.layout-hud .stream-layout-hud {
            display: flex;
            flex-direction: column;
            gap: 12px;
            width: 440px;
            transform-origin: top left;
        }

        body.stream-mode.layout-hud .dashboard-container {
            display: none !important;
        }

        /* Live Race HUD Card */
        .race-hud-card {
            display: flex;
            flex-direction: column;
            gap: 14px;
            border-color: rgba(168, 85, 247, 0.25);
        }

        .race-hud-top {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 12px;
        }

        .race-hud-track {
            font-size: 20px;
            font-weight: 800;
            letter-spacing: 0.4px;
            color: #ffffff;
        }

        .race-hud-pill {
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            font-weight: 700;
            padding: 4px 10px;
            border-radius: 9999px;
            text-transform: uppercase;
            background: rgba(255, 255, 255, 0.08);
            color: var(--text-secondary);
        }

        .race-hud-pill.racing { background: rgba(16, 185, 129, 0.2); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.45); }
        .race-hud-pill.finished { background: rgba(14, 165, 233, 0.2); color: #38bdf8; border: 1px solid rgba(14, 165, 233, 0.45); }
        .race-hud-pill.at_broken { background: rgba(168, 85, 247, 0.25); color: #e9d5ff; border: 1px solid rgba(168, 85, 247, 0.55); }
        .race-hud-pill.crashed { background: rgba(239, 68, 68, 0.2); color: #f87171; border: 1px solid rgba(239, 68, 68, 0.45); }

        .race-hud-timer-row {
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            gap: 16px;
            flex-wrap: wrap;
        }

        .race-hud-timer {
            font-family: 'JetBrains Mono', monospace;
            font-size: 46px;
            font-weight: 700;
            line-height: 1;
            letter-spacing: -1px;
            color: #34d399;
        }

        .race-hud-timer.over-at { color: #f87171; }
        .race-hud-timer.at-broken { color: #c084fc; }

        .race-hud-at-box {
            display: flex;
            flex-direction: column;
            align-items: flex-end;
            font-family: 'JetBrains Mono', monospace;
        }

        .race-hud-at-label {
            font-size: 11px;
            color: var(--text-secondary);
            text-transform: uppercase;
            letter-spacing: 0.6px;
        }

        .race-hud-at-val {
            font-size: 18px;
            font-weight: 700;
            color: #d8b4fe;
        }

        .race-hud-delta {
            font-size: 12px;
            font-weight: 700;
            margin-top: 2px;
        }

        .race-hud-stats-row {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 10px;
        }

        .race-hud-stat {
            background: rgba(255, 255, 255, 0.03);
            border: 1px solid rgba(255, 255, 255, 0.05);
            border-radius: 10px;
            padding: 8px 10px;
        }

        .race-hud-stat-lbl {
            font-size: 10px;
            color: var(--text-secondary);
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }

        .race-hud-stat-val {
            font-family: 'JetBrains Mono', monospace;
            font-size: 16px;
            font-weight: 700;
            margin-top: 2px;
        }

        .steer-bar-wrap {
            display: flex;
            flex-direction: column;
            gap: 6px;
        }

        .steer-bar-track {
            position: relative;
            height: 10px;
            background: rgba(255, 255, 255, 0.06);
            border-radius: 9999px;
            overflow: hidden;
        }

        .steer-bar-center {
            position: absolute;
            left: 50%;
            top: 0;
            bottom: 0;
            width: 2px;
            background: rgba(255, 255, 255, 0.25);
        }

        .steer-bar-thumb {
            position: absolute;
            top: 1px;
            bottom: 1px;
            width: 14px;
            border-radius: 9999px;
            background: #a855f7;
            box-shadow: 0 0 10px rgba(168, 85, 247, 0.7);
            transform: translateX(-50%);
            left: 50%;
        }

        .input-pills-row {
            display: flex;
            justify-content: space-between;
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            color: var(--text-secondary);
        }

        /* Track Progress Panel */
        .track-header-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 12px;
            margin-bottom: 14px;
        }

        .track-summary-pills {
            display: flex;
            gap: 8px;
            flex-wrap: wrap;
        }

        .track-filter-btn {
            background: rgba(255, 255, 255, 0.04);
            border: 1px solid rgba(255, 255, 255, 0.08);
            color: var(--text-secondary);
            padding: 5px 10px;
            border-radius: 9999px;
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.4px;
            cursor: pointer;
            transition: all 0.2s;
            font-family: 'Outfit', sans-serif;
        }

        .track-filter-btn:hover,
        .track-filter-btn.active {
            color: #ffffff;
            background: rgba(168, 85, 247, 0.22);
            border-color: rgba(168, 85, 247, 0.5);
        }

        .tracks-grid {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(220px, 1fr));
            gap: 10px;
            max-height: 360px;
            overflow-y: auto;
            padding-right: 4px;
        }

        .stream-tracks-list {
            display: flex;
            flex-direction: column;
            gap: 8px;
            max-height: 520px;
            overflow-y: auto;
            padding-right: 4px;
        }

        .track-item {
            display: flex;
            justify-content: space-between;
            align-items: center;
            background: rgba(255, 255, 255, 0.025);
            border: 1px solid rgba(255, 255, 255, 0.05);
            border-left: 3px solid rgba(255, 255, 255, 0.2);
            border-radius: 10px;
            padding: 10px 12px;
            gap: 10px;
        }

        .track-item.at_broken {
            border-left-color: var(--accent-purple);
            background: rgba(168, 85, 247, 0.08);
        }

        .track-item.completed {
            border-left-color: var(--accent-green);
            background: rgba(16, 185, 129, 0.07);
        }

        .track-item.not_completed {
            border-left-color: rgba(255, 255, 255, 0.18);
        }

        .track-meta {
            display: flex;
            flex-direction: column;
            gap: 2px;
            min-width: 0;
        }

        .track-name {
            font-weight: 800;
            font-size: 14px;
            letter-spacing: 0.2px;
            color: var(--text-primary);
        }

        .track-times {
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            color: var(--text-secondary);
        }

        .track-badge {
            font-size: 10px;
            font-weight: 800;
            letter-spacing: 0.5px;
            text-transform: uppercase;
            padding: 4px 8px;
            border-radius: 9999px;
            white-space: nowrap;
        }

        .track-badge.at_broken {
            background: rgba(168, 85, 247, 0.22);
            color: #d8b4fe;
            border: 1px solid rgba(168, 85, 247, 0.5);
            box-shadow: 0 0 10px rgba(168, 85, 247, 0.25);
        }

        .track-badge.completed {
            background: rgba(16, 185, 129, 0.18);
            color: #6ee7b7;
            border: 1px solid rgba(16, 185, 129, 0.45);
        }

        .track-badge.not_completed {
            background: rgba(255, 255, 255, 0.05);
            color: var(--text-secondary);
            border: 1px solid rgba(255, 255, 255, 0.1);
        }

        /* Apply configurations based on layout class */
        body.stream-mode.layout-bar .stream-layout-bar {
            display: flex;
            gap: 12px;
            width: 100%;
        }

        body.stream-mode.layout-bar .dashboard-container {
            display: none !important;
        }

        body.stream-mode.layout-incidents .stream-layout-incidents {
            display: flex;
            flex-direction: column;
            gap: 16px;
            width: 320px;
        }

        body.stream-mode.layout-incidents .dashboard-container {
            display: none !important;
        }

        body.stream-mode.layout-diagnostics .stream-layout-diagnostics {
            display: flex;
            flex-direction: column;
            gap: 16px;
            width: 300px;
        }

        body.stream-mode.layout-diagnostics .dashboard-container {
            display: none !important;
        }

        body.stream-mode.layout-chart .side-column {
            display: none !important;
        }

        body.stream-mode.layout-chart .dashboard-container {
            grid-template-columns: 1fr;
        }

        body.stream-mode.layout-chart .metrics-grid {
            display: none !important;
        }

        body.stream-mode.layout-chart .chart-card {
            height: 100vh;
            border-radius: 0;
            border: none;
        }

        body.stream-mode.layout-chart .chart-container {
            height: calc(100vh - 40px);
        }

        footer {
            max-width: 1500px;
            width: 100%;
            margin: 0 auto;
            padding: 24px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-size: 13px;
            color: var(--text-secondary);
            border-top: 1px solid rgba(255, 255, 255, 0.03);
            margin-top: auto;
        }

        footer a {
            color: var(--accent-purple);
            text-decoration: none;
            font-weight: 600;
        }

        footer a:hover {
            text-decoration: underline;
        }

        .control-btn {
            background: rgba(168, 85, 247, 0.12);
            border: 1px solid rgba(168, 85, 247, 0.25);
            color: #ffffff;
            padding: 6px 12px;
            border-radius: 6px;
            cursor: pointer;
            font-size: 12px;
            font-weight: 600;
            display: flex;
            align-items: center;
            gap: 6px;
            transition: all 0.2s;
        }

        .control-btn:hover {
            background: var(--accent-purple);
            box-shadow: 0 0 15px var(--accent-purple-glow);
        }

        kbd {
            background: rgba(255,255,255,0.08);
            border: 1px solid rgba(255,255,255,0.1);
            padding: 2px 5px;
            border-radius: 4px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 10px;
        }

        @keyframes pulse {
            0% { transform: scale(1); opacity: 1; }
            50% { transform: scale(1.25); opacity: 0.4; }
            100% { transform: scale(1); opacity: 1; }
        }

        .counter-changed {
            animation: highlight 0.8s ease;
        }

        @keyframes highlight {
            0% { text-shadow: 0 0 12px rgba(255, 255, 255, 0.8); color: #ffffff; }
            100% { text-shadow: none; }
        }
    </style>
</head>
<body>

    <!-- Standard Header -->
    <header class="stream-hide">
        <div class="logo-section">
            <h1><span>⚡</span> ZEEPKIST AI TELEMETRY</h1>
            <p>Real-time neural network training metrics</p>
        </div>
        <div style="display: flex; align-items: center; gap: 12px;">
            <button class="control-btn" onclick="toggleStreamMode()">
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M5 12h14M12 5l7 7-7 7"/></svg>
                OBS Stream Mode
            </button>
            <div id="statusBadge" class="status-badge">
                <span class="status-dot"></span>
                <span id="statusText">Checking Log...</span>
            </div>
        </div>
    </header>

    <!-- Main Workspace -->
    <main>
        
        <!-- STREAM OVERLAY 1: COMPACT TELEMETRY BAR -->
        <div class="stream-layout-bar">
            <div class="glass-card" style="padding: 10px 16px; flex-grow: 1; display: flex; align-items: center; justify-content: space-between;">
                <div>
                    <div class="metric-label" style="margin: 0; font-size: 10px;">REWARD MEAN</div>
                    <div id="bar_reward" class="metric-value" style="font-size: 22px; font-weight: 800;">-</div>
                </div>
                <div id="bar_reward_trend" class="metric-trend" style="margin: 0; margin-left: 8px;"></div>
            </div>
            
            <div class="glass-card" style="padding: 10px 16px; display: flex; align-items: center; justify-content: space-between; min-width: 150px;">
                <div>
                    <div class="metric-label" style="margin: 0; font-size: 10px;">TIMESTEPS</div>
                    <div id="bar_timesteps" class="metric-value" style="font-size: 22px; font-weight: 800;">-</div>
                </div>
            </div>

            <div class="glass-card" style="padding: 10px 16px; display: flex; align-items: center; justify-content: space-between; min-width: 150px;">
                <div>
                    <div class="metric-label" style="margin: 0; font-size: 10px;">TRAINING TIME</div>
                    <div id="bar_training_time" class="metric-value" style="font-size: 22px; font-weight: 800; color: var(--accent-purple);">-</div>
                </div>
            </div>

            <div class="glass-card" style="padding: 10px 16px; display: flex; align-items: center; justify-content: space-between; min-width: 160px;">
                <div>
                    <div class="metric-label" style="margin: 0; font-size: 10px;">FINISH RATE</div>
                    <div id="bar_fin_rate" class="metric-value" style="font-size: 22px; font-weight: 800; color: var(--accent-green);">-</div>
                </div>
            </div>

            <div class="glass-card" style="padding: 10px 16px; display: flex; align-items: center; justify-content: space-between; min-width: 160px;">
                <div>
                    <div class="metric-label" style="margin: 0; font-size: 10px;">INCIDENTS (CR/ST)</div>
                    <div id="bar_incidents" class="metric-value" style="font-size: 22px; font-weight: 800; color: var(--accent-red);">-</div>
                </div>
            </div>

            <div class="glass-card" style="padding: 10px 16px; display: flex; align-items: center; justify-content: space-between; position: relative; min-width: 180px;">
                <div>
                    <div class="metric-label" style="margin: 0; font-size: 10px;">TRAINING STATUS</div>
                    <div id="bar_status" class="metric-value" style="font-size: 18px; font-weight: 700;">UNKNOWN</div>
                </div>
                <div id="bar_status_dot" class="status-dot" style="position: absolute; right: 16px; top: calc(50% - 4px); width: 8px; height: 8px;"></div>
            </div>
        </div>

        <!-- STREAM OVERLAY 2: INCIDENT FEED -->
        <div class="stream-layout-incidents">
            <div class="glass-card">
                <div class="panel-title">INCIDENT LOGS</div>
                <div id="stream_feed" class="runs-feed" style="max-height: 300px;"></div>
            </div>
            
            <div class="glass-card" style="padding: 18px;">
                <div class="panel-title">INCIDENT RATE</div>
                <div class="progress-section" id="stream_incidents_section">
                    <!-- filled dynamically -->
                </div>
            </div>
        </div>

        <!-- STREAM OVERLAY 3: NEURAL DIAGNOSTICS -->
        <div class="stream-layout-diagnostics">
            <div class="glass-card">
                <div class="panel-title">NEURAL OPTIMIZER</div>
                <div id="stream_diag_list">
                    <!-- filled dynamically -->
                </div>
            </div>
        </div>

        <!-- STREAM OVERLAY 4: RECENT TRACKS / AT BROKEN -->
        <div class="stream-layout-tracks">
            <div class="glass-card" style="padding: 18px;">
                <div class="panel-title" style="margin-bottom: 12px;">
                    <span>TRACK PROGRESS</span>
                    <span id="stream_tracks_summary" style="font-family: 'JetBrains Mono', monospace; font-size: 11px; color: #d8b4fe;">AT: -</span>
                </div>
                <div id="stream_tracks_list" class="stream-tracks-list">
                    <!-- filled dynamically -->
                </div>
            </div>
        </div>

        <!-- STREAM OVERLAY 5: LIVE RACE HUD & TIMER -->
        <div class="stream-layout-hud" id="streamHudRoot">
            <div class="glass-card race-hud-card" style="padding: 18px;">
                <div class="race-hud-top">
                    <div>
                        <div class="metric-label" style="margin: 0; font-size: 10px;">CURRENT TRACK</div>
                        <div id="shud_track" class="race-hud-track">--</div>
                    </div>
                    <span id="shud_status" class="race-hud-pill">STANDBY</span>
                </div>
                <div class="race-hud-timer-row">
                    <div id="shud_timer" class="race-hud-timer">00:00.000</div>
                    <div class="race-hud-at-box">
                        <span class="race-hud-at-label">AUTHOR TIME</span>
                        <span id="shud_at" class="race-hud-at-val">--</span>
                        <span id="shud_delta" class="race-hud-delta"></span>
                    </div>
                </div>
                <div class="race-hud-stats-row">
                    <div class="race-hud-stat">
                        <div class="race-hud-stat-lbl">TRIES</div>
                        <div id="shud_tries" class="race-hud-stat-val">0</div>
                    </div>
                    <div class="race-hud-stat">
                        <div class="race-hud-stat-lbl">SPEED</div>
                        <div id="shud_speed" class="race-hud-stat-val">--</div>
                    </div>
                    <div class="race-hud-stat">
                        <div class="race-hud-stat-lbl">PROGRESS</div>
                        <div id="shud_wp" class="race-hud-stat-val">--</div>
                    </div>
                </div>
                <div class="steer-bar-wrap">
                    <div class="steer-bar-track">
                        <div class="steer-bar-center"></div>
                        <div id="shud_steer_thumb" class="steer-bar-thumb"></div>
                    </div>
                    <div class="input-pills-row">
                        <span id="shud_steer_txt">STEER 0.00</span>
                        <span id="shud_brake_txt">BRAKE 0.00</span>
                        <span id="shud_arms_txt">ARMS 0.00</span>
                    </div>
                </div>
            </div>
        </div>

        <!-- NORMAL DASHBOARD CONTAINER -->
        <div class="dashboard-container">
            
            <!-- Left Main Column -->
            <div class="main-column">

                <!-- Live Race HUD & Timer -->
                <div class="glass-card race-hud-card">
                    <div class="race-hud-top">
                        <div>
                            <div class="metric-label" style="margin: 0; font-size: 10px;">LIVE RACE HUD</div>
                            <div id="hud_track" class="race-hud-track">--</div>
                        </div>
                        <span id="hud_status" class="race-hud-pill">STANDBY</span>
                    </div>
                    <div class="race-hud-timer-row">
                        <div id="hud_timer" class="race-hud-timer">00:00.000</div>
                        <div class="race-hud-at-box">
                            <span class="race-hud-at-label">AUTHOR TIME</span>
                            <span id="hud_at" class="race-hud-at-val">--</span>
                            <span id="hud_delta" class="race-hud-delta"></span>
                        </div>
                    </div>
                    <div class="race-hud-stats-row">
                        <div class="race-hud-stat">
                            <div class="race-hud-stat-lbl">TRIES</div>
                            <div id="hud_tries" class="race-hud-stat-val">0</div>
                        </div>
                        <div class="race-hud-stat">
                            <div class="race-hud-stat-lbl">SPEED</div>
                            <div id="hud_speed" class="race-hud-stat-val">--</div>
                        </div>
                        <div class="race-hud-stat">
                            <div class="race-hud-stat-lbl">TRACK PROGRESS</div>
                            <div id="hud_wp" class="race-hud-stat-val">--</div>
                        </div>
                    </div>
                    <div class="steer-bar-wrap">
                        <div class="steer-bar-track">
                            <div class="steer-bar-center"></div>
                            <div id="hud_steer_thumb" class="steer-bar-thumb"></div>
                        </div>
                        <div class="input-pills-row">
                            <span id="hud_steer_txt">STEER 0.00</span>
                            <span id="hud_brake_txt">BRAKE 0.00</span>
                            <span id="hud_arms_txt">ARMS 0.00</span>
                        </div>
                    </div>
                </div>
                
                <!-- Core Metrics Grid -->
                <div class="metrics-grid">
                    <div class="glass-card metric-card primary">
                        <div class="metric-label">EPISODE REWARD MEAN (ep_rew_mean)</div>
                        <div id="rewardMean" class="metric-value">-</div>
                        <div id="rewardTrend" class="metric-trend">
                            <span class="trend-neutral">⏳ Awaiting neural update...</span>
                        </div>
                    </div>

                    <div class="glass-card metric-card">
                        <div class="metric-label">EPISODE LENGTH MEAN</div>
                        <div id="epLength" class="metric-value">-</div>
                        <div class="metric-label" style="margin-top: 8px; font-size: 10px;">AVERAGE STEPS</div>
                    </div>

                    <div class="glass-card metric-card">
                        <div class="metric-label">TOTAL TIMESTEPS</div>
                        <div id="totalTimesteps" class="metric-value">-</div>
                        <div id="totalTimestepsRate" class="metric-trend" style="font-weight: 400; color: var(--text-secondary);">-</div>
                    </div>

                    <div class="glass-card metric-card">
                        <div class="metric-label">UPDATES</div>
                        <div id="iterations" class="metric-value">-</div>
                        <div class="metric-label" style="margin-top: 8px; font-size: 10px;">OPTIMIZER UPDATES</div>
                    </div>

                    <div class="glass-card metric-card">
                        <div class="metric-label">SIMULATION FPS</div>
                        <div id="fpsRate" class="metric-value">-</div>
                        <div class="metric-label" style="margin-top: 8px; font-size: 10px;">SAMPLES / HZ</div>
                    </div>

                    <div class="glass-card metric-card">
                        <div class="metric-label">TOTAL TRAINING TIME</div>
                        <div id="totalTrainingTime" class="metric-value">-</div>
                        <div class="metric-label" style="margin-top: 8px; font-size: 10px;">ACCUMULATED SIM TIME</div>
                    </div>
                </div>

                <!-- History Chart -->
                <div class="glass-card chart-card">
                    <div class="metric-label" style="margin-bottom: 0;">REWARD GRADIENT HISTORY</div>
                    <div class="chart-container">
                        <canvas id="rewardChart"></canvas>
                    </div>
                </div>

                <!-- Track Progress & Recent Tracks -->
                <div class="glass-card">
                    <div class="track-header-row">
                        <div class="panel-title" style="margin-bottom: 0;">
                            <span>RECENT TRACKS &amp; AUTHOR TIMES</span>
                        </div>
                        <div class="track-summary-pills">
                            <button class="track-filter-btn active" data-filter="all" onclick="setTrackFilter('all')">All (<span id="trk_cnt_all">0</span>)</button>
                            <button class="track-filter-btn" data-filter="at_broken" onclick="setTrackFilter('at_broken')">AT Broken (<span id="trk_cnt_at">0</span>)</button>
                            <button class="track-filter-btn" data-filter="completed" onclick="setTrackFilter('completed')">Completed (<span id="trk_cnt_comp">0</span>)</button>
                            <button class="track-filter-btn" data-filter="not_completed" onclick="setTrackFilter('not_completed')">Not Completed (<span id="trk_cnt_nc">0</span>)</button>
                        </div>
                    </div>
                    <div id="tracksGrid" class="tracks-grid">
                        <div class="trend-neutral" style="font-size: 12px; padding: 12px 0;">Loading track progress...</div>
                    </div>
                </div>
            </div>

            <!-- Right Sidebar Column -->
            <div class="side-column">
                
                <!-- Neural Diagnostics Panel -->
                <div class="glass-card">
                    <div class="panel-title">NEURAL DIAGNOSTICS</div>
                    <div id="diag_list">
                        <div class="diag-row">
                            <span class="diag-name">Learning Rate</span>
                            <span id="diag_lr" class="diag-val">-</span>
                        </div>
                        <div class="diag-row">
                            <span class="diag-name">Value Loss</span>
                            <span id="diag_val_loss" class="diag-val">-</span>
                        </div>
                        <div class="diag-row">
                            <span class="diag-name">Entropy Loss</span>
                            <span id="diag_ent_loss" class="diag-val">-</span>
                        </div>
                        <div class="diag-row">
                            <span class="diag-name">Explained Variance</span>
                            <span id="diag_exp_var" class="diag-val">-</span>
                        </div>
                        <div class="diag-row">
                            <span class="diag-name">Approx KL</span>
                            <span id="diag_kl" class="diag-val">-</span>
                        </div>
                        <div class="diag-row">
                            <span class="diag-name">Policy Loss</span>
                            <span id="diag_policy_loss" class="diag-val">-</span>
                        </div>
                    </div>
                </div>

                <!-- Reset Statistics (Incidents) -->
                <div class="glass-card">
                    <div class="panel-title">
                        <span>INCIDENT REPORT</span>
                        <span id="totalResetsBadge" style="font-family: 'JetBrains Mono', monospace; font-size: 11px; background: rgba(255,255,255,0.06); padding: 2px 6px; border-radius: 4px;">RUNS: -</span>
                    </div>
                    <div class="progress-section">
                        <!-- Finishes -->
                        <div class="progress-row">
                            <div class="progress-header">
                                <span style="color: var(--accent-green);">Finishes</span>
                                <div><span id="stat_fin_cnt">-</span> (<span id="stat_fin_pct">-</span>%)</div>
                            </div>
                            <div class="progress-bar-bg">
                                <div id="stat_fin_bar" class="progress-bar-fill finish" style="width: 0%"></div>
                            </div>
                        </div>
                        
                        <!-- Crashes -->
                        <div class="progress-row">
                            <div class="progress-header">
                                <span style="color: var(--accent-red);">Crashes</span>
                                <div><span id="stat_crash_cnt">-</span> (<span id="stat_crash_pct">-</span>%)</div>
                            </div>
                            <div class="progress-bar-bg">
                                <div id="stat_crash_bar" class="progress-bar-fill crash" style="width: 0%"></div>
                            </div>
                        </div>

                        <!-- Stuck -->
                        <div class="progress-row">
                            <div class="progress-header">
                                <span style="color: var(--accent-amber);">Stuck</span>
                                <div><span id="stat_stuck_cnt">-</span> (<span id="stat_stuck_pct">-</span>%)</div>
                            </div>
                            <div class="progress-bar-bg">
                                <div id="stat_stuck_bar" class="progress-bar-fill stuck" style="width: 0%"></div>
                            </div>
                        </div>
                    </div>
                </div>

                <!-- Recent Runs Feed -->
                <div class="glass-card">
                    <div class="panel-title">RECENT RUNS</div>
                    <div id="recentResetsFeed" class="runs-feed">
                        <div class="trend-neutral" style="font-size: 12px; text-align: center; padding: 20px 0;">Awaiting reset logs...</div>
                    </div>
                </div>

            </div>
        </div>

    </main>

    <!-- Footer -->
    <footer class="stream-hide">
        <div>Zeepkist AI Telemetry &bull; <span style="font-family: 'JetBrains Mono', monospace; font-size: 11px;">v1.2.0</span></div>
        <div>Stream URLs: <a href="?stream=true&layout=hud" target="_blank">?layout=hud</a> | <a href="?stream=true&layout=tracks" target="_blank">?layout=tracks</a> | <a href="?stream=true&layout=bar" target="_blank">?layout=bar</a> | <a href="?stream=true&layout=chart" target="_blank">?layout=chart</a> | <a href="?stream=true&layout=incidents" target="_blank">?layout=incidents</a> | <a href="?stream=true&layout=diagnostics" target="_blank">?layout=diagnostics</a></div>
    </footer>

    <script>
        let chart = null;
        let lastChartKey = '';
        let lastRewardValue = null;
        let isStreamMode = false;
        let activeLayout = 'default';
        let activeTrackFilter = 'all';
        let cachedTrackProgress = null;
        let liveHudState = null;
        let liveHudFetchedAt = 0;

        function init() {
            const urlParams = new URLSearchParams(window.location.search);
            if (urlParams.get('stream') === 'true') {
                isStreamMode = true;
                document.body.classList.add('stream-mode');
                
                activeLayout = urlParams.get('layout') || 'bar';
                document.body.classList.add('layout-' + activeLayout);

                const scaleParam = parseFloat(urlParams.get('scale'));
                if (!isNaN(scaleParam) && scaleParam > 0.2 && scaleParam <= 4.0) {
                    const hudEl = document.getElementById('streamHudRoot');
                    if (hudEl) hudEl.style.transform = `scale(${scaleParam})`;
                }
            }

            setupChart();
            pollData();
            pollLiveHud();
            setInterval(pollData, 2000);
            setInterval(pollLiveHud, 250);
            requestAnimationFrame(tickLiveTimer);
        }

        function toggleStreamMode() {
            const url = new URL(window.location.href);
            if (isStreamMode) {
                url.searchParams.delete('stream');
                url.searchParams.delete('layout');
                url.searchParams.delete('scale');
            } else {
                url.searchParams.set('stream', 'true');
                
                // Show options
                const choice = prompt("Select stream overlay layout:\\n1: Horizontal Bar\\n2: Chart Only\\n3: Incident Feed\\n4: Neural Optimizer\\n5: Track Progress (Recent / AT Broken)\\n6: Live Race HUD & Timer", "6");
                if (choice === "1") url.searchParams.set('layout', 'bar');
                else if (choice === "2") url.searchParams.set('layout', 'chart');
                else if (choice === "3") url.searchParams.set('layout', 'incidents');
                else if (choice === "4") url.searchParams.set('layout', 'diagnostics');
                else if (choice === "5") url.searchParams.set('layout', 'tracks');
                else if (choice === "6") url.searchParams.set('layout', 'hud');
                else url.searchParams.set('layout', 'hud');
            }
            window.location.href = url.toString();
        }

        function setupChart() {
            const ctx = document.getElementById('rewardChart').getContext('2d');
            
            let gradient = ctx.createLinearGradient(0, 0, 0, 400);
            gradient.addColorStop(0, 'rgba(168, 85, 247, 0.25)');
            gradient.addColorStop(1, 'rgba(168, 85, 247, 0.0)');

            chart = new Chart(ctx, {
                type: 'line',
                data: {
                    labels: [],
                    datasets: [{
                        label: 'ep_rew_mean',
                        data: [],
                        borderColor: '#a855f7',
                        borderWidth: 3,
                        backgroundColor: gradient,
                        fill: true,
                        tension: 0.35,
                        pointBackgroundColor: '#c084fc',
                        pointBorderColor: '#060608',
                        pointBorderWidth: 2,
                        pointRadius: 3,
                        pointHoverRadius: 6
                    }]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: {
                        legend: { display: false },
                        tooltip: {
                            backgroundColor: 'rgba(15, 15, 20, 0.95)',
                            titleFont: { family: 'Outfit', size: 13, weight: 'bold' },
                            bodyFont: { family: 'JetBrains Mono', size: 12 },
                            borderColor: 'rgba(255, 255, 255, 0.08)',
                            borderWidth: 1,
                            padding: 12,
                            displayColors: false,
                            callbacks: {
                                label: function(context) {
                                    return `Reward Mean: ${context.raw.toFixed(2)}`;
                                }
                            }
                        }
                    },
                    scales: {
                        x: {
                            grid: { color: 'rgba(255, 255, 255, 0.03)', drawBorder: false },
                            ticks: { color: 'rgba(255, 255, 255, 0.4)', font: { family: 'JetBrains Mono', size: 11 } }
                        },
                        y: {
                            grid: { color: 'rgba(255, 255, 255, 0.03)', drawBorder: false },
                            ticks: { color: 'rgba(255, 255, 255, 0.4)', font: { family: 'JetBrains Mono', size: 11 } }
                        }
                    }
                }
            });
        }

        function formatTime(seconds) {
            const h = Math.floor(seconds / 3600);
            const m = Math.floor((seconds % 3600) / 60);
            const s = seconds % 60;
            return `${h.toString().padStart(2, '0')}:${m.toString().padStart(2, '0')}:${s.toString().padStart(2, '0')}`;
        }

        function formatNumber(num) {
            return num.toString().replace(/\\B(?=(\\d{3})+(?!\\d))/g, ",");
        }

        function formatScientfic(num) {
            if (Math.abs(num) < 0.0001 && num !== 0) {
                return num.toExponential(4);
            }
            return num.toFixed(5);
        }

        function animateValue(id, formattedValue) {
            const el = document.getElementById(id);
            if (!el) return;
            
            const prevText = el.innerText;
            if (prevText !== formattedValue) {
                el.innerText = formattedValue;
                el.classList.remove('counter-changed');
                void el.offsetWidth;
                el.classList.add('counter-changed');
            }
        }

        function pollData() {
            fetch('/data', { cache: 'no-store' })
                .then(res => res.json())
                .then(data => {
                    updateStatus(data.active);
                    
                    // Handle reset stats
                    updateResetStats(data.reset_stats);
                    
                    // Handle recent run feed
                    updateRunFeed(data.recent_resets);

                    // Handle recent tracks & AT Broken progress
                    if (data.track_progress) {
                        cachedTrackProgress = data.track_progress;
                        updateTrackProgress(data.track_progress);
                    }

                    // Update total training time
                    const totalTrainingSeconds = data.total_training_time || 0;
                    animateValue('totalTrainingTime', formatTime(totalTrainingSeconds));
                    animateValue('bar_training_time', formatTime(totalTrainingSeconds));

                    if (!data.history || data.history.length === 0) return;
                    
                    const latest = data.latest || data.history[data.history.length - 1];
                    
                    // Update core metrics
                    animateValue('rewardMean', latest.ep_rew_mean.toFixed(2));
                    animateValue('epLength', latest.ep_len_mean.toFixed(0));
                    animateValue('totalTimesteps', formatNumber(latest.total_timesteps));
                    animateValue('totalTimestepsRate', `${latest.time_elapsed > 0 ? (latest.total_timesteps / latest.time_elapsed).toFixed(1) : 0} steps/sec`);
                    animateValue('iterations', latest.iteration.toString());
                    animateValue('fpsRate', `${latest.fps.toFixed(0)} Hz`);
                    
                    // Update stream layout bar
                    animateValue('bar_reward', latest.ep_rew_mean.toFixed(1));
                    animateValue('bar_timesteps', formatNumber(latest.total_timesteps));
                    
                    // Update neural diagnostics sidebar
                    animateValue('diag_lr', formatScientfic(latest.learning_rate));
                    animateValue('diag_val_loss', latest.value_loss.toFixed(5));
                    animateValue('diag_ent_loss', latest.entropy_loss.toFixed(3));
                    animateValue('diag_exp_var', latest.explained_variance.toFixed(3));
                    animateValue('diag_kl', latest.approx_kl.toFixed(5));
                    animateValue('diag_policy_loss', latest.loss.toFixed(5));

                    // Highlight colors
                    const rewColor = latest.ep_rew_mean >= 0 ? 'var(--accent-green)' : 'var(--accent-red)';
                    const rewEl = document.getElementById('rewardMean');
                    if (rewEl) rewEl.style.color = rewColor;
                    const barRewEl = document.getElementById('bar_reward');
                    if (barRewEl) barRewEl.style.color = rewColor;

                    updateTrend(latest.ep_rew_mean);

                    // Sync Neural diagnostics overlay
                    syncDiagnosticsOverlay(latest);

                    // Update Chart
                    const labels = data.history.map(item => item.total_timesteps >= 1000 ? `${(item.total_timesteps / 1000).toFixed(1)}k` : item.total_timesteps.toString());
                    const rewards = data.history.map(item => item.ep_rew_mean);
                    const chartKey = `${data.history.length}:${latest.total_timesteps}:${latest.ep_rew_mean.toFixed(2)}`;
                    
                    if (labels.length > 0 && chartKey !== lastChartKey) {
                        chart.data.labels = labels;
                        chart.data.datasets[0].data = rewards;
                        
                        if (rewards.length >= 2) {
                            const lastVal = rewards[rewards.length - 1];
                            const prevVal = rewards[rewards.length - 2];
                            if (lastVal > prevVal) {
                                chart.data.datasets[0].borderColor = '#10b981';
                                chart.data.datasets[0].pointBackgroundColor = '#34d399';
                            } else {
                                chart.data.datasets[0].borderColor = '#a855f7';
                                chart.data.datasets[0].pointBackgroundColor = '#c084fc';
                            }
                        }
                        
                        chart.update('none');
                        lastChartKey = chartKey;
                    }
                })
                .catch(err => {
                    console.error('Error fetching data:', err);
                    updateStatus(false, true);
                });
        }

        function updateStatus(active, error = false) {
            const badge = document.getElementById('statusBadge');
            const text = document.getElementById('statusText');
            
            const barStatus = document.getElementById('bar_status');
            const barDot = document.getElementById('bar_status_dot');

            badge.className = 'status-badge';
            
            if (error) {
                text.innerText = 'OFFLINE';
                badge.classList.add('idle');
                badge.style.borderColor = 'rgba(239, 68, 68, 0.4)';
                
                if (barStatus) {
                    barStatus.innerText = 'OFFLINE';
                    barStatus.style.color = 'var(--accent-red)';
                }
                if (barDot) {
                    barDot.style.backgroundColor = 'var(--accent-red)';
                    barDot.style.boxShadow = '0 0 12px var(--accent-red)';
                }
            } else if (active) {
                text.innerText = 'TRAINING LIVE';
                badge.classList.add('live');
                badge.style.borderColor = 'rgba(16, 185, 129, 0.4)';
                
                if (barStatus) {
                    barStatus.innerText = 'TRAINING';
                    barStatus.style.color = 'var(--accent-green)';
                }
                if (barDot) {
                    barDot.style.backgroundColor = 'var(--accent-green)';
                    barDot.style.boxShadow = '0 0 12px var(--accent-green)';
                    barDot.style.animation = 'pulse 1.5s infinite';
                }
            } else {
                text.innerText = 'IDLE / SAVED';
                badge.classList.add('idle');
                badge.style.borderColor = 'rgba(245, 158, 11, 0.4)';
                
                if (barStatus) {
                    barStatus.innerText = 'IDLE';
                    barStatus.style.color = 'var(--accent-amber)';
                }
                if (barDot) {
                    barDot.style.backgroundColor = 'var(--accent-amber)';
                    barDot.style.boxShadow = '0 0 12px var(--accent-amber)';
                    barDot.style.animation = 'none';
                }
            }
        }

        function updateTrend(currentVal) {
            const trendContainer = document.getElementById('rewardTrend');
            const barTrend = document.getElementById('bar_reward_trend');
            if (!trendContainer) return;

            if (lastRewardValue === null) {
                lastRewardValue = currentVal;
                return;
            }

            const diff = currentVal - lastRewardValue;
            if (diff !== 0) {
                const isUp = diff > 0;
                const sign = isUp ? '+' : '';
                const arrow = isUp ? '▲' : '▼';
                const trendClass = isUp ? 'trend-up' : 'trend-down';
                
                trendContainer.innerHTML = `<span class="${trendClass}">${arrow} ${sign}${diff.toFixed(2)} since update</span>`;
                if (barTrend) {
                    barTrend.innerHTML = `<span class="${trendClass}" style="font-size: 11px;">${arrow} ${sign}${diff.toFixed(1)}</span>`;
                }
                lastRewardValue = currentVal;
            }
        }

        function updateResetStats(stats) {
            if (!stats) return;
            
            const total = stats.total;
            const crashed = stats.crashed;
            const stuck = stats.stuck;
            const finished = stats.finished;
            
            const crashPct = total > 0 ? (crashed / total * 100).toFixed(1) : '0.0';
            const stuckPct = total > 0 ? (stuck / total * 100).toFixed(1) : '0.0';
            const finPct = total > 0 ? (finished / total * 100).toFixed(1) : '0.0';

            // Sidebar stats
            animateValue('totalResetsBadge', `RUNS: ${total}`);
            
            animateValue('stat_fin_cnt', finished);
            animateValue('stat_fin_pct', finPct);
            document.getElementById('stat_fin_bar').style.width = finPct + '%';

            animateValue('stat_crash_cnt', crashed);
            animateValue('stat_crash_pct', crashPct);
            document.getElementById('stat_crash_bar').style.width = crashPct + '%';

            animateValue('stat_stuck_cnt', stuck);
            animateValue('stat_stuck_pct', stuckPct);
            document.getElementById('stat_stuck_bar').style.width = stuckPct + '%';

            // Stream layouts update
            animateValue('bar_fin_rate', `${finPct}%`);
            animateValue('bar_incidents', `${crashed}/${stuck}`);

            // Incident Overlay Layout
            const strIncidentsContainer = document.getElementById('stream_incidents_section');
            if (strIncidentsContainer && activeLayout === 'incidents') {
                strIncidentsContainer.innerHTML = `
                    <div class="progress-row">
                        <div class="progress-header">
                            <span style="color: var(--accent-green);">Finishes</span>
                            <div>${finished} (${finPct}%)</div>
                        </div>
                        <div class="progress-bar-bg"><div class="progress-bar-fill finish" style="width: ${finPct}%"></div></div>
                    </div>
                    <div class="progress-row">
                        <div class="progress-header">
                            <span style="color: var(--accent-red);">Crashes</span>
                            <div>${crashed} (${crashPct}%)</div>
                        </div>
                        <div class="progress-bar-bg"><div class="progress-bar-fill crash" style="width: ${crashPct}%"></div></div>
                    </div>
                    <div class="progress-row">
                        <div class="progress-header">
                            <span style="color: var(--accent-amber);">Stuck</span>
                            <div>${stuck} (${stuckPct}%)</div>
                        </div>
                        <div class="progress-bar-bg"><div class="progress-bar-fill stuck" style="width: ${stuckPct}%"></div></div>
                    </div>
                `;
            }
        }

        function updateRunFeed(resets) {
            const feed = document.getElementById('recentResetsFeed');
            const streamFeed = document.getElementById('stream_feed');
            if (!feed) return;
            
            if (!resets || resets.length === 0) {
                feed.innerHTML = `<div class="trend-neutral" style="font-size: 12px; text-align: center; padding: 20px 0;">Awaiting reset logs...</div>`;
                if (streamFeed) streamFeed.innerHTML = feed.innerHTML;
                return;
            }

            let html = '';
            resets.forEach(run => {
                const formattedReward = run.reward.toLocaleString(undefined, {minimumFractionDigits: 1, maximumFractionDigits: 1});
                const colorLabel = run.reward >= 0 ? 'var(--accent-green)' : '';
                
                html += `
                    <div class="run-feed-item ${run.category}">
                        <div class="run-info">
                            <span class="run-cat">${run.category.toUpperCase()}</span>
                            <span class="run-reason" title="${run.reason}">${run.reason}</span>
                        </div>
                        <div class="run-reward" style="color: ${colorLabel}">${formattedReward}</div>
                    </div>
                `;
            });

            feed.innerHTML = html;
            if (streamFeed && activeLayout === 'incidents') {
                streamFeed.innerHTML = html;
            }
        }

        function syncDiagnosticsOverlay(latest) {
            const strDiagList = document.getElementById('stream_diag_list');
            if (strDiagList && activeLayout === 'diagnostics') {
                strDiagList.innerHTML = `
                    <div class="diag-row">
                        <span class="diag-name">Learning Rate</span>
                        <span class="diag-val">${formatScientfic(latest.learning_rate)}</span>
                    </div>
                    <div class="diag-row">
                        <span class="diag-name">Value Loss</span>
                        <span class="diag-val">${latest.value_loss.toFixed(5)}</span>
                    </div>
                    <div class="diag-row">
                        <span class="diag-name">Entropy Loss</span>
                        <span class="diag-val">${latest.entropy_loss.toFixed(3)}</span>
                    </div>
                    <div class="diag-row">
                        <span class="diag-name">Explained Var</span>
                        <span class="diag-val">${latest.explained_variance.toFixed(3)}</span>
                    </div>
                    <div class="diag-row">
                        <span class="diag-name">Approx KL</span>
                        <span class="diag-val">${latest.approx_kl.toFixed(5)}</span>
                    </div>
                    <div class="diag-row">
                        <span class="diag-name">Policy Loss</span>
                        <span class="diag-val">${latest.loss.toFixed(5)}</span>
                    </div>
                `;
            }
        }

        function setTrackFilter(filterKey) {
            activeTrackFilter = filterKey;
            document.querySelectorAll('.track-filter-btn').forEach(btn => {
                btn.classList.toggle('active', btn.getAttribute('data-filter') === filterKey);
            });
            if (cachedTrackProgress) {
                updateTrackProgress(cachedTrackProgress);
            }
        }

        function updateTrackProgress(tp) {
            if (!tp || !tp.tracks) return;
            const summary = tp.summary || { at_broken: 0, completed: 0, not_completed: 0, total: tp.tracks.length };

            animateValue('trk_cnt_all', String(summary.total));
            animateValue('trk_cnt_at', String(summary.at_broken));
            animateValue('trk_cnt_comp', String(summary.completed));
            animateValue('trk_cnt_nc', String(summary.not_completed));

            const streamSummary = document.getElementById('stream_tracks_summary');
            if (streamSummary) {
                streamSummary.innerText = `AT ${summary.at_broken} | DONE ${summary.completed} | TODO ${summary.not_completed}`;
            }

            const renderTrackRow = (t) => {
                const bestStr = t.best_time !== null ? `${t.best_time.toFixed(3)}s` : '--';
                const atStr = t.author_time !== null ? `AT ${t.author_time.toFixed(3)}s` : '';
                const timeLine = atStr ? `${bestStr} / ${atStr}` : bestStr;
                return `
                    <div class="track-item ${t.status_key}">
                        <div class="track-meta">
                            <span class="track-name">${t.name}</span>
                            <span class="track-times">${timeLine}</span>
                        </div>
                        <span class="track-badge ${t.status_key}">${t.status}</span>
                    </div>
                `;
            };

            const grid = document.getElementById('tracksGrid');
            if (grid) {
                const filtered = activeTrackFilter === 'all'
                    ? tp.tracks
                    : tp.tracks.filter(t => t.status_key === activeTrackFilter);
                grid.innerHTML = filtered.length > 0
                    ? filtered.map(renderTrackRow).join('')
                    : `<div class="trend-neutral" style="font-size: 12px; padding: 12px 0;">No tracks match this filter.</div>`;
            }

            const streamList = document.getElementById('stream_tracks_list');
            if (streamList && activeLayout === 'tracks') {
                // Show recent completed / AT broken tracks first (up to 15 in compact OBS overlay)
                streamList.innerHTML = tp.tracks.slice(0, 15).map(renderTrackRow).join('');
            }
        }

        function formatRaceTime(sec) {
            const s = Math.max(0, Number(sec) || 0);
            const mins = Math.floor(s / 60);
            const rem = s - mins * 60;
            const whole = Math.floor(rem);
            const ms = Math.floor((rem - whole) * 1000);
            return `${String(mins).padStart(2, '0')}:${String(whole).padStart(2, '0')}.${String(ms).padStart(3, '0')}`;
        }

        function pollLiveHud() {
            fetch('/live_hud', { cache: 'no-store' })
                .then(res => res.json())
                .then(hud => {
                    liveHudState = hud;
                    liveHudFetchedAt = performance.now();
                    renderLiveHud(hud, hud.race_time || 0);
                })
                .catch(() => {});
        }

        function tickLiveTimer() {
            if (liveHudState && liveHudState.status === 'RACING') {
                const extra = (performance.now() - liveHudFetchedAt) / 1000.0;
                const estTime = (liveHudState.race_time || 0) + Math.min(extra, 1.0);
                renderLiveHudTimerOnly(liveHudState, estTime);
            }
            requestAnimationFrame(tickLiveTimer);
        }

        function renderLiveHudTimerOnly(hud, displayTime) {
            const at = hud.author_time;
            const timeStr = formatRaceTime(displayTime);
            const isAtBroken = hud.status === 'AT BROKEN';
            const isOverAt = at && at > 0 && displayTime > at;

            ['hud', 'shud'].forEach(p => {
                const tEl = document.getElementById(`${p}_timer`);
                if (tEl) {
                    tEl.innerText = timeStr;
                    tEl.className = 'race-hud-timer' + (isAtBroken ? ' at-broken' : (isOverAt ? ' over-at' : ''));
                }
                const dEl = document.getElementById(`${p}_delta`);
                if (dEl) {
                    if (at && at > 0) {
                        const diff = displayTime - at;
                        const sign = diff >= 0 ? '+' : '-';
                        dEl.innerText = `${sign}${Math.abs(diff).toFixed(3)}s`;
                        dEl.style.color = diff <= 0 ? '#34d399' : '#f87171';
                    } else {
                        dEl.innerText = '';
                    }
                }
            });
        }

        function renderLiveHud(hud, displayTime) {
            if (!hud) return;
            renderLiveHudTimerOnly(hud, displayTime);

            const status = hud.status || 'STANDBY';
            const statusCls = status === 'RACING' ? 'racing'
                : (status === 'AT BROKEN' ? 'at_broken'
                : (status === 'FINISHED' ? 'finished'
                : (status === 'CRASHED' ? 'crashed' : '')));

            const atStr = hud.author_time ? formatRaceTime(hud.author_time) : '--';
            const triesStr = (hud.tries !== null && hud.tries !== undefined) ? String(hud.tries) : '0';
            const speedStr = (hud.speed !== null && hud.speed !== undefined) ? `${Number(hud.speed).toFixed(1)} m/s` : '--';
            const wpStr = hud.total_wps > 0 ? `${Math.min(100, Math.round((hud.wp / hud.total_wps) * 100))}%` : '--';
            const steer = Math.max(-1, Math.min(1, Number(hud.steer) || 0));
            const brake = Number(hud.brake) || 0;
            const arms = Number(hud.arms) || 0;
            const steerPct = ((steer + 1) * 50).toFixed(1);

            ['hud', 'shud'].forEach(p => {
                const trk = document.getElementById(`${p}_track`);
                if (trk) trk.innerText = hud.track_name || hud.track_uid || '--';
                const st = document.getElementById(`${p}_status`);
                if (st) {
                    st.innerText = status;
                    st.className = `race-hud-pill ${statusCls}`;
                }
                const atEl = document.getElementById(`${p}_at`);
                if (atEl) atEl.innerText = atStr;
                const trEl = document.getElementById(`${p}_tries`);
                if (trEl) trEl.innerText = triesStr;
                const spEl = document.getElementById(`${p}_speed`);
                if (spEl) spEl.innerText = speedStr;
                const wpEl = document.getElementById(`${p}_wp`);
                if (wpEl) wpEl.innerText = wpStr;

                const thumb = document.getElementById(`${p}_steer_thumb`);
                if (thumb) thumb.style.left = `${steerPct}%`;
                const sTxt = document.getElementById(`${p}_steer_txt`);
                if (sTxt) sTxt.innerText = `STEER ${steer >= 0 ? '+' : ''}${steer.toFixed(2)}`;
                const bTxt = document.getElementById(`${p}_brake_txt`);
                if (bTxt) bTxt.innerText = `BRAKE ${brake.toFixed(2)}`;
                const aTxt = document.getElementById(`${p}_arms_txt`);
                if (aTxt) aTxt.innerText = `ARMS ${arms.toFixed(2)}`;
            });
        }

        window.onload = init;
    </script>
</body>
</html>
"""

class DashboardHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def _send_bytes(self, status_code, content_type, payload):
        try:
            self.send_response(status_code)
            if content_type:
                self.send_header("Content-type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            # Client closed or aborted the connection before receiving the full response
            pass

    def do_GET(self):
        parsed_url = urllib.parse.urlparse(self.path)
        path = parsed_url.path
        
        if path == "/" or path == "":
            self._send_bytes(200, "text/html; charset=utf-8", HTML_TEMPLATE.encode("utf-8"))
            
        elif path == "/data":
            # Check training activity
            is_active = False
            if os.path.exists(LOG_FILEPATH):
                last_mod = os.path.getmtime(LOG_FILEPATH)
                is_active = (time.time() - last_mod) < 20.0
                
            data = parse_logs(LOG_FILEPATH)
            
            track_progress = parse_track_progress()
            response_data = {
                "active": is_active,
                "latest": data["history"][-1] if data["history"] else None,
                "history": data["history"],
                "reset_stats": data["reset_stats"],
                "recent_resets": data["recent_resets"],
                "total_training_time": data["total_training_time"],
                "track_progress": track_progress
            }
            
            self._send_bytes(200, "application/json", json.dumps(response_data).encode("utf-8"))

        elif path == "/live_hud":
            hud = get_live_hud()
            self._send_bytes(200, "application/json", json.dumps(hud).encode("utf-8"))
            
        else:
            self._send_bytes(404, "text/plain; charset=utf-8", b"404 Not Found")

def run_server():
    server_address = ("", PORT)
    httpd = ThreadingHTTPServer(server_address, DashboardHandler)
    print("="*60)
    print(f" ZEEPKIST AI TELEMETRY SERVER STARTED")
    print(f" Dashboard URL:  http://localhost:{PORT}")
    print(f" OBS Overlay:    http://localhost:{PORT}/?stream=true")
    print(f" Close with Ctrl+C")
    print("="*60)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server...")
        httpd.server_close()
        print("Server stopped.")

if __name__ == "__main__":
    run_server()
