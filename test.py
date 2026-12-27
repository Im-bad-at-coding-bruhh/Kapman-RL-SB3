"""
Evaluate Kapman checkpoints.

Examples:
    python eval_kapman.py checkpoints_v2/kapman_masked_ppo_1400000_steps.zip \
                          checkpoints_v2/kapman_masked_ppo_1500000_steps.zip \
                          --episodes 50 --mode both
                          
    Use Kapman_Finally.zip for the final model

Launches its own game instance on a spare port (default 6000). Use --no-launch
if you started one yourself. Do NOT use a training port while training runs.
"""
import os

# os.environ["QT_QPA_PLATFORM"] = "offscreen"

import argparse
import csv
import importlib
import subprocess
import time
from collections import Counter

import numpy as np
import torch as th
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.utils import get_action_masks



# Must be defined in __main__ with the same name: the checkpoints were pickled
# from a script run as __main__, so SB3 looks for __main__.KapmanCustomCNN on load.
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

        self.linear = nn.Sequential(nn.Linear(n_flatten, features_dim), nn.ReLU())

    def forward(self, observations: th.Tensor) -> th.Tensor:
        return self.linear(self.cnn(observations))


N_STACK = 4


def newest_frame(o, per_frame):
    """Newest frame (per_frame, H, W) of a stacked obs shaped (1, C*N, H, W) or (C*N, H, W)."""
    o = np.asarray(o)
    if o.ndim == 4:
        o = o[0]
    return o[-per_frame:]


def new_map_stats():
    return {"walls": None, "left": None, "deaths": None, "visits": None, "ghosts": None, "n": 0}


def add_death(stats, frame):
    kap = np.argwhere(frame[1] > 0.5)
    if len(kap):
        if stats["deaths"] is None:
            stats["deaths"] = np.zeros(frame.shape[1:], dtype=np.int32)
        stats["deaths"][kap[0][0], kap[0][1]] += 1


def run_episodes(model, env, n_episodes, deterministic, per_frame=None, stats=None):
    if per_frame is None:
        per_frame = env.observation_space.shape[0] // N_STACK
    if stats is None:
        stats = new_map_stats()
    rows = []
    life_loss_pellets = []   # pellets remaining each time a life is lost
    obs = env.reset()

    for ep in range(n_episodes):
        done = False
        steps = 0
        lives = 3
        lives_lost = 0
        info = {}
        counted_final = False

        while not done:
            prev_frame = newest_frame(obs, per_frame)
            masks = get_action_masks(env)
            action, _ = model.predict(obs, action_masks=masks, deterministic=deterministic)
            obs, _, dones, infos = env.step(action)
            info = infos[0]
            steps += 1
            done = bool(dones[0])

            # on the last step the env auto-resets, so read the final frame from terminal_observation
            src = info["terminal_observation"] if (done and "terminal_observation" in info) else obs
            frame = newest_frame(src, per_frame)

            # time spent per cell (Kapman) and where hunter ghosts hang out
            if stats["visits"] is None:
                stats["visits"] = np.zeros(frame.shape[1:], dtype=np.int64)
                stats["ghosts"] = np.zeros(frame.shape[1:], dtype=np.int64)
            stats["visits"] += (frame[1] > 0.5)
            stats["ghosts"] += (frame[2] > 0.5)

            if info.get("lives", lives) < lives:
                lives_lost += lives - info["lives"]
                lives = info["lives"]
                life_loss_pellets.append(info["pellets_remaining"])
                counted_final = done
                # non-final death: this step's frame already shows the respawn, so use the frame
                # from just before the step; final death: terminal_observation is the real position
                add_death(stats, frame if done else prev_frame)

        # leftover pills at the end of this episode
        if stats["left"] is None:
            stats["left"] = np.zeros(frame.shape[1:], dtype=np.float64)
        stats["left"] += (frame[4] > 0.5)
        stats["walls"] = frame[0]
        stats["n"] += 1

        if info.get("is_success"):
            cause = "cleared"
        elif info.get("TimeLimit.truncated"):
            cause = "timeout"
        else:
            cause = "died"
            if not counted_final:
                # final death not reflected in the lives counter
                lives_lost += 1
                life_loss_pellets.append(info.get("pellets_remaining", -1))
                add_death(stats, frame)

        rows.append({
            "episode": ep,
            "cause": cause,
            "pellets_eaten": info.get("pellets_eaten", 0),
            "pellets_remaining": info.get("pellets_remaining", 0),
            "energizers_remaining": info.get("energyizers_remaining", -1),
            "steps": steps,
            "lives_lost": lives_lost,
        })
        print(f"  ep {ep + 1:>3}/{n_episodes}: {cause:<7} eaten={rows[-1]['pellets_eaten']:>3} "
              f"left={rows[-1]['pellets_remaining']:>3} steps={steps:>4} lives_lost={lives_lost}")

    return rows, life_loss_pellets, stats


def print_maps(stats, csv_path=None, label=""):
    """ASCII maps: which pills are still there at the end, and where lives are lost."""
    if not stats["n"] or stats["left"] is None:
        return
    walls = stats["walls"] > 0.5
    n = stats["n"]
    frac = stats["left"] / n
    H, W = walls.shape

    print(f"\n--- Leftover pills at episode end ({n} episodes) ---")
    print("# wall | . corridor | 1-9 = pill still there in 10%..90% of episodes | * = 95-100%")
    for r in range(H):
        line = ""
        for c in range(W):
            if walls[r, c]:
                line += "#"
            elif frac[r, c] >= 0.95:
                line += "*"
            elif frac[r, c] >= 0.10:
                line += str(min(9, int(frac[r, c] * 10)))
            else:
                line += "."
        print(f"{r:>2} {line}")
    print("   " + "".join(str(c % 10) for c in range(W)) + "   (column index, last digit)")

    common = np.argwhere(frac >= 0.5)
    if len(common):
        print(f"\n{len(common)} pills were still there in >=50% of episodes: "
              f"rows {common[:, 0].min()}-{common[:, 0].max()}, cols {common[:, 1].min()}-{common[:, 1].max()}")

    def rel_map(title, arr):
        print(f"\n--- {title} ---")
        print("# wall | . never | 1-9 = relative time spent in that cell")
        mx = arr.max()
        for r in range(H):
            line = ""
            for c in range(W):
                if walls[r, c]:
                    line += "#"
                elif arr[r, c] > 0:
                    line += str(max(1, int(np.ceil(9 * arr[r, c] / mx))))
                else:
                    line += "."
            print(f"{r:>2} {line}")

    if stats.get("visits") is not None and stats["visits"].sum() > 0:
        rel_map("Where Kapman spends his time", stats["visits"])
        rel_map("Where hunter ghosts spend their time", stats["ghosts"])
        if len(common):
            r0, r1 = common[:, 0].min(), common[:, 0].max()
            kv, gv = stats["visits"], stats["ghosts"]
            kshare = kv[r0:r1 + 1].sum() / max(kv.sum(), 1)
            gshare = gv[r0:r1 + 1].sum() / max(gv.sum(), 1)
            print(f"\nrows {r0}-{r1} (where the leftover pills are): "
                  f"Kapman spends {kshare:.1%} of his time there, hunter ghosts {gshare:.1%}")

    if stats["deaths"] is not None and stats["deaths"].sum() > 0:
        d = stats["deaths"]
        print(f"\n--- Where lives were lost ({int(d.sum())} deaths) ---")
        print("# wall | . none | 1-9 = relative number of deaths in that cell")
        mx = d.max()
        for r in range(H):
            line = ""
            for c in range(W):
                if walls[r, c]:
                    line += "#"
                elif d[r, c] > 0:
                    line += str(max(1, int(np.ceil(9 * d[r, c] / mx))))
                else:
                    line += "."
            print(f"{r:>2} {line}")
        top = np.dstack(np.unravel_index(np.argsort(-d, axis=None)[:8], d.shape))[0]
        print("most deadly cells (row, col, deaths): " +
              ", ".join(f"({r},{c},{int(d[r, c])})" for r, c in top if d[r, c] > 0))

    if csv_path:
        import csv as _csv
        with open(csv_path, "w", newline="") as f:
            w = _csv.writer(f)
            w.writerow(["label", "row", "col", "pill_left_fraction", "deaths"])
            deaths = stats["deaths"] if stats["deaths"] is not None else np.zeros_like(frac, dtype=int)
            for r in range(H):
                for c in range(W):
                    if frac[r, c] > 0 or deaths[r, c] > 0:
                        w.writerow([label, r, c, round(float(frac[r, c]), 3), int(deaths[r, c])])
        print(f"\nMap data saved to {csv_path}")


def summarize(label, rows, life_loss_pellets):
    n = len(rows)
    causes = Counter(r["cause"] for r in rows)
    eaten = np.array([r["pellets_eaten"] for r in rows])
    steps = np.array([r["steps"] for r in rows])
    lost = np.array([r["lives_lost"] for r in rows])
    failures = [r for r in rows if r["cause"] != "cleared"]

    print(f"\n=== {label} ===")
    print(f"episodes: {n}")
    print(f"cleared: {causes['cleared']} ({causes['cleared'] / n:.0%})   "
          f"died: {causes['died']}   timeout: {causes['timeout']}")
    print(f"pellets eaten: mean {eaten.mean():.1f}, median {np.median(eaten):.0f}")
    if failures:
        left = np.array([r["pellets_remaining"] for r in failures])
        print(f"pellets left on failed episodes: mean {left.mean():.1f}, median {np.median(left):.0f}")
    print(f"episode length: mean {steps.mean():.0f}, median {np.median(steps):.0f}")
    print(f"lives lost per episode: mean {lost.mean():.2f}")
    all_pills = [r for r in rows if r["pellets_remaining"] == 0]
    stuck = [r for r in all_pills if r["cause"] != "cleared"]
    print(f"episodes with every pill eaten: {len(all_pills)}; of those NOT cleared "
          f"(an energizer left): {len(stuck)}")

    if life_loss_pellets:
        bins = [(0, 10), (11, 30), (31, 60), (61, 120), (121, 240)]
        arr = np.array(life_loss_pellets)
        print("pellets remaining when a life was lost:")
        for lo, hi in bins:
            c = int(((arr >= lo) & (arr <= hi)).sum())
            print(f"   {lo:>3}-{hi:<3} left: {c:>4}  ({c / len(arr):.0%})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--mode", choices=["deterministic", "stochastic", "both"], default="both")
    ap.add_argument("--port", type=int, default=6000)
    ap.add_argument("--executable", default="/home/mba/kapman/build/bin/kapman")
    ap.add_argument("--no-launch", action="store_true")
    ap.add_argument("--csv", default="eval_results.csv")
    ap.add_argument("--partial-k", type=int, default=0,
                    help="evaluate endgame starts with exactly this many pills left (needs kapman_v3 + RESET:k patch)")
    ap.add_argument("--env-module", default="kapman",
                    help="module providing KapmanEnv (use kapman_v3 for v3 checkpoints)")
    args = ap.parse_args()

    KapmanEnv = importlib.import_module(args.env_module).KapmanEnv

    game_proc = None
    env = None
    all_rows = []
    try:
        if not args.no_launch:
            game_proc = subprocess.Popen(
                [args.executable, "--port", str(args.port)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            time.sleep(5)

        if args.partial_k > 0:
            kwargs = dict(port=args.port, partial_start_prob=1.0, partial_k_range=(args.partial_k, args.partial_k))
        else:
            kwargs = dict(port=args.port)
        env = DummyVecEnv([lambda: KapmanEnv(**kwargs)])
        env = VecFrameStack(env, n_stack=4, channels_order="first")

        modes = ["deterministic", "stochastic"] if args.mode == "both" else [args.mode]

        for ckpt in args.checkpoints:
            # custom_objects: skip the pickled LR/clip schedules (not needed for eval)
            model = MaskablePPO.load(
                ckpt, env=env, device="cpu",
                custom_objects={
                    "learning_rate": 0.0,
                    "lr_schedule": lambda _: 0.0,
                    "clip_range": lambda _: 0.2,
                },
            )
            for mode in modes:
                label = f"{os.path.basename(ckpt)} [{mode}]"
                print(f"\nRunning {label} ...")
                rows, loss, stats = run_episodes(model, env, args.episodes, mode == "deterministic")
                summarize(label, rows, loss)
                print_maps(stats, csv_path=f"maps_{os.path.basename(ckpt)}_{mode}.csv", label=label)
                for r in rows:
                    all_rows.append({"checkpoint": os.path.basename(ckpt), "mode": mode, **r})

        if all_rows:
            with open(args.csv, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
                w.writeheader()
                w.writerows(all_rows)
            print(f"\nPer-episode results saved to {args.csv}")
    finally:
        if env is not None:
            env.close()
        if game_proc is not None:
            game_proc.terminate()
            game_proc.wait()


if __name__ == "__main__":
    main()