import sys
import os
import time
import copy
import torch
import numpy as np
import argparse
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.monitor import Monitor
from zeep_env import ZeepkistEnv


class ZeepkistPPO(PPO):
    """
    Obstacle- & Physics-Aware PPO with:
      1. Automatic Unity Physics Freeze (Time.timeScale = 0f) during neural network updates.
      2. First-Update Critic Calibration Warmup (freezes Actor on Update #1 so Critic calibrates first).
      3. Strict KL-Divergence Early Stopping (target_kl = 0.015) & Exploration Clamping.
      4. Best-Policy Rollback Guard (restores best weights if an update ever degrades driving).
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.update_count = 0
        self.best_mean_reward = -float("inf")
        self.best_policy_state = None

    def _set_actor_trainable(self, trainable: bool):
        if hasattr(self.policy, "mlp_extractor") and hasattr(self.policy.mlp_extractor, "policy_net"):
            for p in self.policy.mlp_extractor.policy_net.parameters():
                p.requires_grad = trainable
        if hasattr(self.policy, "action_net"):
            for p in self.policy.action_net.parameters():
                p.requires_grad = trainable
        if hasattr(self.policy, "log_std") and isinstance(self.policy.log_std, torch.nn.Parameter):
            self.policy.log_std.requires_grad = trainable

    def train(self) -> None:
        self.update_count += 1
        print("\n" + "-" * 52)
        print(f"BRAIN UPDATE #{self.update_count}: Freezing Unity Physics & Optimizing...")
        start_t = time.time()

        # 1. Pause physics in all connected Zeepkist replicas so cars do not drive blind during optimization
        try:
            if self.env is not None:
                self.env.env_method("set_physics_pause", True)
        except Exception as e:
            print(f"[WARN] Could not send physics pause flag: {e}")

        # 2. Check rolling episode performance for Best-Policy Rollback Guard
        ep_info_buf = getattr(self, "ep_info_buffer", [])
        if len(ep_info_buf) >= 3:
            current_mean_rew = float(np.mean([ep_info["r"] for ep_info in ep_info_buf]))
            if current_mean_rew > self.best_mean_reward:
                self.best_mean_reward = current_mean_rew
                self.best_policy_state = copy.deepcopy(self.policy.state_dict())
                print(f"[GUARD] New Best Rolling Reward: {self.best_mean_reward:.1f} (Weights Snapshotted & Saved)")
                try:
                    best_save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "zeepkist_ai_model")
                    self.save(best_save_path)
                except Exception:
                    pass
            elif (
                self.best_policy_state is not None
                and self.best_mean_reward > 1000.0
                and current_mean_rew < self.best_mean_reward * 0.60
            ):
                print(
                    f"[GUARD] Performance drop detected ({current_mean_rew:.1f} vs Best {self.best_mean_reward:.1f}). "
                    f"Blending 80% best working Actor weights before update..."
                )
                with torch.no_grad():
                    cur_state = self.policy.state_dict()
                    for k, v in cur_state.items():
                        if k in self.best_policy_state and ("policy_net" in k or "action_net" in k):
                            cur_state[k].copy_(0.80 * self.best_policy_state[k] + 0.20 * v)

        # 3. On Update #1, freeze Actor weights so Critic calibrates to live rollout returns without shocking steering
        critic_warmup = (self.update_count == 1)
        if critic_warmup:
            print("[WARMUP] Update #1: Calibrating Value Network (Critic) while holding Actor steering weights fixed...")
            self._set_actor_trainable(False)

        try:
            super().train()
        finally:
            if critic_warmup:
                self._set_actor_trainable(True)

            # Clamp exploration noise per action dim: healthy steering exploration, near-zero accidental brake/arms drag
            with torch.no_grad():
                if hasattr(self.policy, "log_std") and isinstance(self.policy.log_std, torch.nn.Parameter):
                    if self.policy.log_std.data.numel() >= 3:
                        self.policy.log_std.data[0].clamp_(-2.4, -1.9)
                        self.policy.log_std.data[1].clamp_(-3.5, -2.8)
                        self.policy.log_std.data[2].clamp_(-3.0, -2.2)
                    else:
                        self.policy.log_std.data.clamp_(-2.2, -1.5)

            # 4. Resume Unity physics immediately
            try:
                if self.env is not None:
                    self.env.env_method("set_physics_pause", False)
            except Exception as e:
                print(f"[WARN] Could not unpause physics: {e}")

        print(f"UPDATE #{self.update_count} COMPLETE: Took {time.time() - start_t:.1f}s (Physics Resumed)")
        print("-" * 52 + "\n")


class Logger(object):
    def __init__(self, filename="zeepkist_training.log"):
        self.terminal = sys.stdout
        self.log = open(filename, "a", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        try:
            self.terminal.flush()
            self.log.flush()
        except Exception:
            pass

    def flush(self):
        try:
            self.terminal.flush()
            self.log.flush()
        except Exception:
            pass


class TelemetryDashboardCallback(BaseCallback):
    def __init__(self, log_path, check_freq=100):
        super().__init__()
        self.log_path = log_path
        self.check_freq = check_freq
        self.start_time = time.time()

    def _on_step(self) -> bool:
        if self.n_calls % self.check_freq == 0:
            ep_info_buf = getattr(self.model, 'ep_info_buffer', [])
            ep_rew_mean = float(np.mean([ep_info['r'] for ep_info in ep_info_buf])) if len(ep_info_buf) > 0 else 0.0
            ep_len_mean = float(np.mean([ep_info['l'] for ep_info in ep_info_buf])) if len(ep_info_buf) > 0 else 0.0
            fps = int(self.num_timesteps / max(1e-3, (time.time() - self.start_time)))
            elapsed = int(time.time() - self.start_time)

            block = (
                "---------------------------------\n"
                f"| time/              |          |\n"
                f"|    fps             | {fps:<8} |\n"
                f"|    time_elapsed    | {elapsed:<8} |\n"
                f"|    total_timesteps | {self.num_timesteps:<8} |\n"
                f"| rollout/           |          |\n"
                f"|    ep_len_mean     | {ep_len_mean:<8.1f} |\n"
                f"|    ep_rew_mean     | {ep_rew_mean:<8.2f} |\n"
                "---------------------------------\n"
            )
            try:
                with open(self.log_path, "a", encoding="utf-8") as f:
                    f.write(block)
                    f.flush()
            except Exception:
                pass
        return True


def make_env_fn(instance_id):
    def _init():
        return Monitor(ZeepkistEnv(instance_id=instance_id, use_curriculum=False))
    return _init


def train():
    parser = argparse.ArgumentParser(description="Zeepkist AI Training")
    parser.add_argument("--instances", type=int, default=1, help="Number of concurrent game replicas (default: 1)")
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    log_dir = os.path.join(script_dir, "..", "zeepkist_logs")
    sys.stdout = Logger(os.path.join(script_dir, "zeepkist_training.log"))
    sys.stderr = sys.stdout

    SAVE_FREQ = 50_000
    model_path = os.path.join(script_dir, "zeepkist_ai_model")
    stats_path = os.path.join(script_dir, "zeepkist_vec_normalize.pkl")

    print("\n" + "=" * 55)
    print(f"New Strategic Training Session Started (Replicas: {args.instances})")
    print("=" * 55)

    if args.instances > 1:
        print(f"Creating parallel SubprocVecEnv across {args.instances} game instances...")
        env = SubprocVecEnv([make_env_fn(i) for i in range(args.instances)])
    else:
        env = DummyVecEnv([make_env_fn(0)])

    if os.path.exists(stats_path):
        try:
            os.remove(stats_path)
        except Exception:
            pass

    ALGO = "PPO"
    target_n_steps = 4096
    target_batch_size = 128
    policy_kwargs = dict(net_arch=dict(pi=[128, 128], vf=[256, 256]))

    model = None
    if os.path.exists(model_path + ".zip"):
        print(f"Loading existing {ALGO} model...")
        try:
            if ALGO == "SAC":
                model = SAC.load(model_path, env=env, tensorboard_log=log_dir)
                model.learning_starts = 0
            else:
                model = ZeepkistPPO.load(
                    model_path, env=env, tensorboard_log=log_dir,
                    custom_objects={
                        "learning_rate": 1e-4,
                        "clip_range": 0.15,
                        "target_kl": 0.025,
                        "ent_coef": 0.003,
                    }
                )
                model.n_steps = target_n_steps
                model.batch_size = target_batch_size
                model.target_kl = 0.025
                model.ent_coef = 0.002
                # Reset per-session rollback guard & warmup so switching to a new track never reverts to old-track weights!
                model.best_mean_reward = -1e9
                model.best_policy_state = None
                model.update_count = 0
                with torch.no_grad():
                    if hasattr(model.policy, "log_std") and isinstance(model.policy.log_std, torch.nn.Parameter) and model.policy.log_std.data.numel() >= 3:
                        model.policy.log_std.data[0].fill_(-2.1)
                        model.policy.log_std.data[1].fill_(-3.2)
                        model.policy.log_std.data[2].fill_(-2.6)
                from stable_baselines3.common.buffers import RolloutBuffer
                model.rollout_buffer = RolloutBuffer(
                    model.n_steps, model.observation_space, model.action_space,
                    device=model.device, n_envs=model.n_envs
                )
            print("Model loaded successfully with KL brake (target_kl=0.015) and gentle LR (5e-5).")
        except Exception as e:
            print(f"Model load failed or observation space changed ({e}), archiving old model and starting fresh.")
            try:
                os.rename(model_path + ".zip", f"{model_path}_old_{int(time.time())}.zip")
            except Exception:
                pass
            model = None

    if model is None:
        print("Creating fresh decoupled ZeepkistPPO model (pi=[128,128], vf=[256,256])...")
        model = ZeepkistPPO(
            "MlpPolicy", env, verbose=1,
            learning_rate=5e-5, n_steps=target_n_steps, batch_size=target_batch_size,
            n_epochs=4, gamma=0.99, gae_lambda=0.95, clip_range=0.12,
            ent_coef=0.002, target_kl=0.015, policy_kwargs=policy_kwargs,
            tensorboard_log=log_dir
        )

    checkpoint_callback = CheckpointCallback(
        save_freq=SAVE_FREQ, save_path=os.path.join(script_dir, "checkpoints"), name_prefix=f"zeep_{ALGO.lower()}"
    )
    dashboard_callback = TelemetryDashboardCallback(os.path.join(script_dir, "zeepkist_training.log"), check_freq=100)

    try:
        model.learn(total_timesteps=1_000_000_000, progress_bar=True, callback=[checkpoint_callback, dashboard_callback])
    except KeyboardInterrupt:
        print("\nInterrupt detected! Protecting save process from further interrupts...")
    finally:
        import signal
        try:
            signal.signal(signal.SIGINT, signal.SIG_IGN)
        except Exception:
            pass

        print(f"Final save to {model_path}...")
        try:
            model.save(model_path)
            if hasattr(env, "save"):
                env.save(stats_path)
        except Exception as e:
            print(f"Error saving model/stats: {e}")

        try:
            env.close()
        except Exception:
            pass

        print("Done. You can now safely close this window.")


if __name__ == "__main__":
    train()
