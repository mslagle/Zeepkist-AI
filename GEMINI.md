# Zeepkist AI Project State

## Architecture
- **Mod (C# BepInEx):** Direct input hooking via Harmony Prefix patches, telemetry streaming (UDP 9090+), pre-race track corridor & multi-ghost TCP server (9092+), 9-beam 25m surface-normal filtered `SphereCast` obstacle array, physics freeze (`Time.timeScale = 0f`) during neural network optimization, and In-Game Telemetry HUD (`OnGUI`).
- **Dual-Layer Track & Race-Line Mapper (`scripts/python/track_analyzer.py`):**
  - Combines Unity C# pre-race corridor obstacle sweeps (`lc`, `rc`, `so`) with multi-percentile GTR ghosts (15%, 30%, 50%, 65%, 80%) and historical AI run recordings (`scripts/python/runs/<LevelHash>/*.json`).
  - Filters strictly for trajectory segments that **did not intercept any object** (survived segment $k$ and $k+1$), ranks them by fastest traversal time + exit speed, and stitches the **Master Strategic Racing Line**.
- **Environment (`scripts/python/zeep_env.py`):** 55-dimensional `gymnasium` environment (`ZeepkistEnv`) with verified `SpawnCount` reset handshakes, safe-corridor speed rewards, and online fast-line relabeling.
- **Training Pipeline:**
  - **Obstacle-Aware Behavioral Cloning (`scripts/python/pretrain_bc.py`):** Jointly pretrains decoupled Actor (`pi=[128,128]`) and Critic (`vf=[256,256]`) networks on the Master Strategic Racing Line plus synthetic obstacle-avoidance states.
  - **Reinforcement Learning (`scripts/python/train.py`):** `ZeepkistPPO` with automatic Unity physics freeze during `train()`, Update #1 Critic calibration warmup, KL-divergence early stopping (`target_kl=0.015`), and Best-Policy Rollback Guard.
- **Automated Launcher:** `scripts/launch_instances.ps1` for launching windowed instances with auto-track loading.

## Network Protocol
- **Telemetry (Out):** Binary via UDP (Default 9090, +10 per instance). Includes `Position`, `Rotation`, `Velocity`, `AngularVelocity`, `Speed`, `IsSpawned`, `GhostLoaded`, `GhostReady`, `CheckpointReached`, `IsSlipping`, `IsGrounded`, `SurfaceFriction`, `GroundNormal`, `CPDir`, `CPRelPos`, `LevelHash`, `ResetReason`, 9 `Lidar` floats (25m range), and `SpawnCount` (int).
- **Input (In):** Binary via UDP (Default 9091, +10 per instance). Header structure `<fffBBi` (18 bytes) followed by JSON `{p, t, rew, pause, track}`.
- **Ghost & Corridor Data (TCP):** Binary JSON payload on TCP (Default 9092, +10 per instance) containing primary frames annotated with `[lc, rc, so]` corridor bounds and `AltGhosts` percentile trajectories.

## Streaming & Game Window Visibility Rules
- **Always keep the Zeepkist game window visible on the user's desktop** — the user is streaming live.
- **Never launch `Zeepkist.exe` from a background agent, backgrounded Python subprocess, or hidden shell**, as Windows spawns it without a visible desktop window (`MainWindowHandle = 0`).
- **Single-instance = normal Fullscreen mode:** When launching only 1 instance (`-Instances 1`), always start Zeepkist in normal Fullscreen mode (native resolution). Only use side-by-side windowed mode (`960x540`) when launching multiple instances (`-Instances > 1`).
- **Always use `scripts/launch_instances.ps1`** (with `-RebuildMod:$false` when no C# changes were made) in a foreground command when starting Zeepkist, OR trigger the interactive Windows Scheduled Task `ZeepkistAiLauncher` (`scripts/launch_visible.ps1` + `scripts/next_track.txt`) which launches Zeepkist in the user's interactive desktop Session 1.
- **Keep the visible window alive across track switches:** Once a visible Zeepkist window is running, switch maps in-game via the UDP port `9091` JSON `"track"` field (which bounces cleanly through `3D_MainMenu`), and only fall back to `ZeepkistAiLauncher` if the game exits.

## Autonomous Training Optimization Rule
- **Proactively enhance the model & training pipeline whenever results stall:** If check-ins show training progress or AT breaks have plateaued, do not wait for permission — diagnose the bottleneck and implement targeted improvements (BC/PPO hyperparameters, replay/warm-start, teacher primitives, or reward shaping) while preserving `zeepkist_ai_model.zip` (never resetting the model) and keeping the visible game window running.
- **Visual check-in evaluation:** On every check-in, capture 3 sequential screenshots of the live Zeepkist window (e.g. spaced ~2s apart) and inspect them visually via `read_file` to evaluate driving lines, HUD telemetry, speed, and any failure modes.
- **Two-phase campaign priority (Complete First, Then AT):** Always prioritize getting a clean pure-NN completion on **all Adventure tracks in the entire game** (not just EZ/A/B/C) first before spending time optimizing Completed tracks to beat Author Times.
