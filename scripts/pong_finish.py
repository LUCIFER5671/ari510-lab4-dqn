"""Part 3 wrap-up from the finished run in results/pong (no training):
  1. plots/pong.png: per-game scores, 20-game rolling average, random-agent line
  2. greedy videos from selected checkpoints (same logic and seed as the notebook's record_atari_video)
Also writes results/pong/video_stats.json with each video's score and when each point was won or lost.

Usage (repo root):  .venv/Scripts/python scripts/pong_finish.py
"""
import json
import os
import sys

import imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pong_train import AtariDQN, make_atari, REPO_ROOT  # noqa: E402

RUN_DIR = os.path.join(REPO_ROOT, "results", "pong")
VIDEO_SEED = 7   # same as the notebook
VIDEOS = [("checkpoint_200000.pt", "pong_200k.mp4"),
          ("checkpoint_500000.pt", "pong_500k.mp4"),
          ("checkpoint_1000000.pt", "pong_1M.mp4"),
          ("final.pt", "pong_final.mp4")]
device = "cuda" if torch.cuda.is_available() else "cpu"


def make_plot():
    scores = pd.read_csv(os.path.join(RUN_DIR, "scores.csv"))
    random_mean = float(open(os.path.join(RUN_DIR, "random_score.txt")).readline())
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(scores["step"], scores["score"], alpha=0.25, linewidth=0.8, label="per-game score")
    ax.plot(scores["step"], scores["score"].rolling(20).mean(), linewidth=2, label="20-game rolling average")
    ax.axhline(random_mean, color="gray", linestyle="--", label=f"random agent ({random_mean:.1f})")
    ax.set_xlabel("training step"); ax.set_ylabel("score")
    ax.set_ylim(-22, 22)
    ax.set_title("DQN on Pong (PongNoFrameskip-v4), 2M steps")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x / 1e6:g}M" if x else "0"))
    ax.grid(alpha=0.3); ax.legend(loc="upper left")
    out = os.path.join(REPO_ROOT, "plots", "pong.png")
    fig.tight_layout(); fig.savefig(out, dpi=150)
    print("Saved", out)


def record_atari_video(checkpoint_path, filename, n_actions, max_steps=10_000):
    """The notebook's record_atari_video, plus a record of when each point was scored."""
    net = AtariDQN(n_actions).to(device)
    net.load_state_dict(torch.load(checkpoint_path, map_location=device)["model"])
    video_env = make_atari(render=True)
    state, info = video_env.reset(seed=VIDEO_SEED)
    frames, score, points = [], 0.0, []
    for _ in range(max_steps):
        frames.append(video_env.render())
        with torch.no_grad():
            action = torch.argmax(net(torch.as_tensor(state, device=device).unsqueeze(0))).item()
        state, reward, terminated, truncated, info = video_env.step(action)
        score += reward
        if reward != 0:
            points.append({"frame": len(frames), "time_s": round(len(frames) / 30, 1), "reward": int(reward)})
        if terminated or truncated:
            break
    imageio.mimsave(filename, frames, fps=30)
    won = sum(p["reward"] > 0 for p in points)
    print(f"Saved {filename} (score {score:.0f}: won {won}, lost {len(points) - won}, {len(frames)} frames)")
    return {"video": os.path.relpath(filename, REPO_ROOT), "checkpoint": os.path.basename(checkpoint_path),
            "score": score, "points_won": won, "points_lost": len(points) - won,
            "frames": len(frames), "seconds": round(len(frames) / 30, 1), "points": points}


if __name__ == "__main__":
    make_plot()
    n_actions = make_atari().action_space.n
    stats = [record_atari_video(os.path.join(RUN_DIR, ckpt), os.path.join(REPO_ROOT, "videos", name), n_actions)
             for ckpt, name in VIDEOS]
    with open(os.path.join(RUN_DIR, "video_stats.json"), "w") as f:
        json.dump(stats, f, indent=1)
