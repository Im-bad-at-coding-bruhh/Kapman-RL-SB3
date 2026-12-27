import os

os.environ["QT_QPA_PLATFORM"] = "offscreen" # Trains Offscreen.......Have a potato pc :(

import gc
import time
import torch as th
import torch.nn as nn
import subprocess
from stable_baselines3.common.vec_env import SubprocVecEnv, VecFrameStack, VecNormalize
from sb3_contrib import MaskablePPO
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback, CallbackList
from stable_baselines3.common.monitor import Monitor
from kapman import KapmanEnv, GAMMA   # GAMMA is shared with the env's reward shaping


# ---------------- Config ----------------
NUM_ENVS = 4                      # lower to 4-6 if your CPU can't keep up
BASE_PORT = 5555
RESUME = True              
CHECKPOINT_DIR = "./checkpoints_v3/"
FINAL_MODEL = "Kapman_Finally.zip"
GAME_EXECUTABLE = "/home/mba/kapman/build/bin/kapman"
LR0 = 3e-4
TOTAL_TIMESTEPS = 3_000_000
ENT0 = 0.03
ENT1 = 0.01

class KapmanCustomCNN(BaseFeaturesExtractor):
    def __init__(self, observation_space, features_dim: int = 512):
        super().__init__(observation_space, features_dim)
        n_input_channels = observation_space.shape[0]

        self.cnn = nn.Sequential(
            nn.Conv2d(n_input_channels, 32, kernel_size=5, stride=1, padding=2),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=2, dilation=2),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )

        with th.no_grad():
            sample = th.as_tensor(observation_space.sample()[None]).float()
            n_flatten = self.cnn(sample).shape[1]

        self.linear = nn.Sequential(
            nn.Linear(n_flatten, features_dim),
            nn.ReLU(),
        )

    def forward(self, observations: th.Tensor) -> th.Tensor:
        return self.linear(self.cnn(observations))


def linear_schedule(initial_value: float):
    """Linear decay from initial_value to 0 over training."""
    return lambda progress_remaining: progress_remaining * initial_value


class GarbageCollectionCallback(BaseCallback):
    def __init__(self, gc_freq: int = 5000, verbose: int = 0):
        super().__init__(verbose)
        self.gc_freq = gc_freq

    def _on_step(self) -> bool:
        if self.n_calls % self.gc_freq == 0:
            gc.collect()
        return True


class EntropyDecay(BaseCallback):
    """Linearly decays ent_coef from initial to final over total_timesteps."""
    def __init__(self, initial_ent, final_ent, total_timesteps, verbose=0):
        super().__init__(verbose)
        self.initial_ent = initial_ent
        self.final_ent = final_ent
        self.total_ts = total_timesteps

    def _on_step(self) -> bool:
        progress = max(0.0, 1.0 - self.num_timesteps / self.total_ts)
        self.model.ent_coef = self.final_ent + (self.initial_ent - self.final_ent) * progress
        return True

    def _on_rollout_end(self) -> None:
        self.logger.record("train/ent_coef_schedule", self.model.ent_coef)


class KapmanMetricsCallback(BaseCallback):
    """
    Episode-level metrics, split by start type so they stay comparable across runs:
      kapman/*                      -> full-maze episodes only
      kapman/endgame_*              -> partial-start (endgame practice) episodes only
    NOTE: SB3's built-in rollout/success_rate mixes both start types.
    """
    def __init__(self, verbose=0):
        super().__init__(verbose)

    def _on_step(self):
        for info in self.locals["infos"]:
            if "episode" not in info:   # Monitor adds "episode" only when an episode ends
                continue
            success = float(info.get("is_success", False))
            if info.get("partial_start", False):
                self.logger.record_mean("kapman/endgame_completion_rate", success)
                self.logger.record_mean("kapman/endgame_ep_len", info["episode"]["l"])
                self.logger.record_mean("kapman/endgame_lives_left", info.get("lives", 0))
            else:
                self.logger.record_mean("kapman/ep_pellets_eaten", info.get("pellets_eaten", 0))
                self.logger.record_mean("kapman/ep_pellets_remaining", info.get("pellets_remaining", 0))
                self.logger.record_mean("kapman/ep_lives_left", info.get("lives", 0))
                self.logger.record_mean("kapman/completion_rate", success)
        return True


if __name__ == "__main__":

    PORTS = [BASE_PORT + i for i in range(NUM_ENVS)]

    # 1. Spawn game background processes
    game_processes = []
    print(f"Launching {len(PORTS)} Kapman instances...")
    for port in PORTS:
        cmd = [GAME_EXECUTABLE, "--port", str(port)]
        p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        game_processes.append(p)

    # 2. Wait for ZMQ sockets to bind
    time.sleep(5)

    def make_env(port):
        def _init():
            env = KapmanEnv(port=port)
            env = Monitor(env)
            return env
        return _init

    env = None
    try:
        env = SubprocVecEnv([make_env(port) for port in PORTS])
        env = VecFrameStack(env, n_stack=4, channels_order="first")
        # Reward normalization only (obs are already 0..1).
        env = VecNormalize(env, norm_obs=False, norm_reward=True, gamma=GAMMA, clip_reward=10.0)

        policy_kwargs = dict(
            features_extractor_class=KapmanCustomCNN,
            features_extractor_kwargs=dict(features_dim=256),
            activation_fn=nn.ReLU,
            normalize_images=False,
        )

        os.makedirs(CHECKPOINT_DIR, exist_ok=True)

        latest_checkpoint = None
        
        if RESUME:
            ckpts = sorted(
                [f for f in os.listdir(CHECKPOINT_DIR) if f.endswith(".zip")],
                key=lambda x: os.path.getmtime(os.path.join(CHECKPOINT_DIR, x))
            )
            if ckpts:
                latest_checkpoint = os.path.join(CHECKPOINT_DIR, ckpts[-1])
                print(f"Resuming from: {latest_checkpoint}")

            reset_timesteps = False
        
        elif latest_checkpoint:
            model = MaskablePPO.load(latest_checkpoint, env=env)
            
        else:
            model = MaskablePPO(
                "CnnPolicy",
                env,
                learning_rate=linear_schedule(LR0),
                n_steps=2048,            # x4 envs = 8192 samples/rollout
                batch_size=512,          # 16 minibatches
                n_epochs=4,
                gamma=GAMMA,
                gae_lambda=0.95,
                clip_range=0.2,
                ent_coef=ENT0,           # decayed by EntropyDecay
                vf_coef=0.5,
                max_grad_norm=0.5,
                target_kl=0.02,
                policy_kwargs=policy_kwargs,
                verbose=1,
                tensorboard_log="./kapman_tb_logs/",
            )

        # save_freq counts env.step() calls (each = NUM_ENVS timesteps)
        checkpoint_callback = CheckpointCallback(
            save_freq=max(100_000 // NUM_ENVS, 1),
            save_path=CHECKPOINT_DIR,
            name_prefix="kapman_masked_ppo",
            save_vecnormalize=True,
        )

        remaining_timesteps = TOTAL_TIMESTEPS if reset_timesteps else max(0, TOTAL_TIMESTEPS - model.num_timesteps)
        print(f"Training for {remaining_timesteps} more steps...")

        callbacks = CallbackList([
            checkpoint_callback,
            KapmanMetricsCallback(),
            EntropyDecay(initial_ent=ENT0, final_ent=ENT1, total_timesteps=TOTAL_TIMESTEPS),
            GarbageCollectionCallback(gc_freq=5000),
        ])

        model.learn(
            total_timesteps=remaining_timesteps,
            callback=callbacks,
            reset_num_timesteps=reset_timesteps,
            progress_bar=True,
        )

        print("Saving final model...")
        model.save(FINAL_MODEL)
        env.save(FINAL_MODEL + "_vecnormalize.pkl")
        th.save(model.policy.state_dict(), "Kapman_2D_MaskedActor_SB3_v3_endgame.pt")
        print("Save successful!")
    finally:
        print("Closing game instances and cleaning up environment...")
        if env is not None:
            env.close()
        for p in game_processes:
            p.terminate()
            p.wait()
        print("Cleanup complete!")