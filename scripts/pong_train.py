"""Part 3 (Pong) DQN training, exported from notebooks/pong_local.ipynb to run outside Jupyter.

The algorithm and settings are the same as the notebook (sections 3.1-3.5). Additions for running it
as a long background job:
  * progress logged to <run_dir>/train.log (and stdout)
  * random-agent score saved to <run_dir>/random_score.txt
  * --resume continues from the latest checkpoint_<step>.pt (same logic as the notebook's RESUME)
  * on Windows, the system is kept awake (no sleep) while this process runs

Usage (from the repo root):
  .venv/Scripts/python scripts/pong_train.py            # full run, 2M steps, into results/pong
  .venv/Scripts/python scripts/pong_train.py --resume   # continue after a stop
"""
import argparse
import glob
import logging
import os
import random
import re
import sys
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import gymnasium as gym
import ale_py
from gymnasium.wrappers import AtariPreprocessing, FrameStackObservation

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ----- Settings (section 3.3 of the notebook) -----
GAME = "PongNoFrameskip-v4"
TOTAL_STEPS = 2_000_000       # agent steps (each step = 4 game frames)
BUFFER_SIZE = 100_000         # replay buffer size
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
GAMMA = 0.99
LEARNING_STARTS = 50_000      # random play to fill the buffer before training starts
TRAIN_EVERY = 4               # one gradient step every 4 agent steps
UPDATE_TARGET_EVERY = 1_000   # steps between target network updates
EPSILON_START, EPSILON_END = 1.0, 0.01
EPSILON_DECAY_STEPS = 150_000 # epsilon goes down linearly from 1.0 to 0.01 over this many steps
CHECKPOINT_EVERY = 100_000


def epsilon_at(step):
    return max(EPSILON_END, EPSILON_START - (EPSILON_START - EPSILON_END) * step / EPSILON_DECAY_STEPS)


# ----- Environment, network, replay buffer (sections 3.1-3.2) -----
gym.register_envs(ale_py)


def make_atari(render=False):
    """The Atari game with standard preprocessing: grayscale, 84x84, one action every 4 frames, 4 stacked frames."""
    env = gym.make(GAME, render_mode="rgb_array" if render else None)
    env = AtariPreprocessing(env, noop_max=30, frame_skip=4, screen_size=84,
                             terminal_on_life_loss=False, grayscale_obs=True, scale_obs=False)
    return FrameStackObservation(env, stack_size=4)


class AtariDQN(nn.Module):
    """The convolutional network from the DQN paper: 4 stacked frames in, one Q-value per action out."""
    def __init__(self, n_actions):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 512), nn.ReLU(),
            nn.Linear(512, n_actions),
        )

    def forward(self, x):
        return self.net(x.float() / 255.0)   # pixels are stored as 0-255; scale them to 0-1


class ReplayBuffer:
    """Memory of past transitions, stored compactly as uint8 (see the notebook for details)."""
    def __init__(self, capacity, state_shape):
        self.capacity = capacity
        self.states = np.zeros((capacity, *state_shape), dtype=np.uint8)
        self.new_frames = np.zeros((capacity, *state_shape[1:]), dtype=np.uint8)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.pos, self.size = 0, 0

    def add(self, state, action, reward, next_state, done):
        i = self.pos
        self.states[i], self.new_frames[i] = state, next_state[-1]
        self.actions[i], self.rewards[i], self.dones[i] = action, reward, done
        self.pos = (self.pos + 1) % self.capacity   # once full, overwrite the oldest transition
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        idx = np.random.randint(0, self.size, size=batch_size)
        states = self.states[idx]
        next_states = np.concatenate([states[:, 1:], self.new_frames[idx][:, None]], axis=1)
        return states, self.actions[idx], self.rewards[idx], next_states, self.dones[idx]


def play_one_game(env, policy, max_steps=10_000):
    """Play one full game with policy(state) -> action, and return the score."""
    state, info = env.reset()
    score = 0.0
    for _ in range(max_steps):
        state, reward, terminated, truncated, info = env.step(policy(state))
        score += reward
        if terminated or truncated:
            break
    return score


# ----- Helpers for running as a background job -----
def keep_awake(log):
    """Windows: ask the OS not to sleep while this process is alive (released automatically on exit)."""
    if sys.platform != "win32":
        return
    import ctypes
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    ok = ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    log.info("Keep-awake (SetThreadExecutionState): %s", "on" if ok else "FAILED")


def setup_logging(run_dir):
    log = logging.getLogger("pong")
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (logging.FileHandler(os.path.join(run_dir, "train.log"), encoding="utf-8"),
              logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        log.addHandler(h)
    return log


def checkpoint_step(path):
    return int(re.search(r"checkpoint_(\d+)", os.path.basename(path)).group(1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--resume", action="store_true", help="continue from the latest checkpoint in the run dir")
    p.add_argument("--run-dir", default=os.path.join(REPO_ROOT, "results", "pong"))
    # The defaults below are the notebook's settings; they are only overridden for smoke tests.
    p.add_argument("--total-steps", type=int, default=TOTAL_STEPS)
    p.add_argument("--learning-starts", type=int, default=LEARNING_STARTS)
    p.add_argument("--checkpoint-every", type=int, default=CHECKPOINT_EVERY)
    p.add_argument("--random-games", type=int, default=3, help="games for the random-agent baseline")
    p.add_argument("--log-every", type=int, default=25_000, help="steps between speed/progress lines")
    p.add_argument("--overwrite", action="store_true",
                   help="allow a fresh (non-resume) start in a run dir that already has checkpoints")
    args = p.parse_args()

    run_dir = os.path.abspath(args.run_dir)
    os.makedirs(run_dir, exist_ok=True)
    log = setup_logging(run_dir)
    scores_file = os.path.join(run_dir, "scores.csv")

    existing = glob.glob(os.path.join(run_dir, "checkpoint_*.pt"))
    if not args.resume and existing and not args.overwrite:
        log.error("%s already has checkpoints. Use --resume to continue, or --overwrite to start over.", run_dir)
        sys.exit(1)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("=" * 70)
    log.info("Start: %s | resume=%s | device=%s%s", " ".join(sys.argv), args.resume, device,
             f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else "")
    log.info("total_steps=%d learning_starts=%d buffer=%d batch=%d lr=%g gamma=%g train_every=%d "
             "target_every=%d eps %.2f->%.2f over %d checkpoint_every=%d run_dir=%s",
             args.total_steps, args.learning_starts, BUFFER_SIZE, BATCH_SIZE, LEARNING_RATE, GAMMA,
             TRAIN_EVERY, UPDATE_TARGET_EVERY, EPSILON_START, EPSILON_END, EPSILON_DECAY_STEPS,
             args.checkpoint_every, run_dir)
    keep_awake(log)

    atari_env = make_atari()
    obs, info = atari_env.reset(seed=0)
    n_actions = atari_env.action_space.n
    log.info("State shape: %s %s | Actions: %d", obs.shape, obs.dtype, n_actions)

    # ----- Random agent baseline (section 3.4) -----
    random_file = os.path.join(run_dir, "random_score.txt")
    if os.path.exists(random_file):
        log.info("Random agent score already saved: %s", open(random_file).read().strip().splitlines()[0])
    else:
        t = time.time()
        random_scores = [play_one_game(atari_env, lambda s: atari_env.action_space.sample())
                         for _ in range(args.random_games)]
        random_mean = float(np.mean(random_scores))
        with open(random_file, "w") as f:
            f.write(f"{random_mean}\n# scores of {len(random_scores)} random games: {random_scores}\n")
        log.info("Random agent scores: %s average: %.2f (%.0fs)", random_scores, random_mean, time.time() - t)

    # ----- Train (section 3.5) -----
    q_net = AtariDQN(n_actions).to(device)
    target_net = AtariDQN(n_actions).to(device)
    optimizer = optim.Adam(q_net.parameters(), lr=LEARNING_RATE)
    buffer = ReplayBuffer(BUFFER_SIZE, atari_env.observation_space.shape)

    start_step, learning_starts = 0, args.learning_starts
    if args.resume:
        ckpts = glob.glob(os.path.join(run_dir, "checkpoint_*.pt"))
        if not ckpts:
            log.error("--resume given but no checkpoint_*.pt found in %s", run_dir)
            sys.exit(1)
        latest = max(ckpts, key=checkpoint_step)
        ckpt = torch.load(latest, map_location=device)
        q_net.load_state_dict(ckpt["model"]); optimizer.load_state_dict(ckpt["optimizer"])
        start_step = ckpt["step"]
        learning_starts = start_step + 10_000   # the buffer starts empty again, so refill it a little first
        log.info("Resuming from %s (step %d); training restarts at step %d", latest, start_step, learning_starts)
    else:
        with open(scores_file, "w") as f:
            f.write("step,score\n")
    target_net.load_state_dict(q_net.state_dict())

    def select_action(state, epsilon):
        if random.random() < epsilon:
            return atari_env.action_space.sample()
        with torch.no_grad():
            q_values = q_net(torch.as_tensor(state, device=device).unsqueeze(0))
        return torch.argmax(q_values).item()

    state, info = atari_env.reset(seed=start_step)
    score, recent_scores, t0 = 0.0, deque(maxlen=20), time.time()
    t_last, step_last, games = time.time(), start_step, 0
    for step in range(start_step, args.total_steps):
        action = select_action(state, epsilon_at(step))
        next_state, reward, terminated, truncated, info = atari_env.step(action)
        # Train on the clipped reward (-1, 0, or +1); keep the real score for the learning curve
        buffer.add(state, action, np.sign(reward), next_state, terminated)
        state = next_state
        score += reward

        if terminated or truncated:   # end of one game
            recent_scores.append(score)
            games += 1
            with open(scores_file, "a") as f:
                f.write(f"{step},{score}\n")
            if len(recent_scores) % 10 == 0 or len(recent_scores) == 20:
                log.info("step %s: avg score (last %d games) = %.1f, epsilon = %.2f, %.0f steps/sec",
                         f"{step:,}", len(recent_scores), np.mean(recent_scores), epsilon_at(step),
                         (step - start_step) / (time.time() - t0))
            state, info = atari_env.reset()
            score = 0.0

        if step >= learning_starts and step % TRAIN_EVERY == 0:
            states, actions, rewards, next_states, dones = buffer.sample(BATCH_SIZE)
            states = torch.as_tensor(states, device=device)
            actions = torch.as_tensor(actions, device=device)
            rewards = torch.as_tensor(rewards, device=device)
            next_states = torch.as_tensor(next_states, device=device)
            dones = torch.as_tensor(dones, device=device)

            q_values = q_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
            with torch.no_grad():
                targets = rewards + GAMMA * target_net(next_states).max(1)[0] * (1 - dones)
            loss = nn.functional.smooth_l1_loss(q_values, targets)   # Huber loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if step % UPDATE_TARGET_EVERY == 0:
            target_net.load_state_dict(q_net.state_dict())

        if (step + 1) % args.checkpoint_every == 0:
            path = os.path.join(run_dir, f"checkpoint_{step + 1}.pt")
            torch.save({"model": q_net.state_dict(), "optimizer": optimizer.state_dict(), "step": step + 1}, path)
            log.info("Saved %s", path)

        if (step + 1) % args.log_every == 0:
            now = time.time()
            rate = (step + 1 - step_last) / (now - t_last)
            remaining = (args.total_steps - step - 1) / rate if rate > 0 else float("nan")
            log.info("progress: step %s/%s (%.1f%%) | %.0f steps/sec (last %d) | training=%s | games=%d | ETA %.1f h",
                     f"{step + 1:,}", f"{args.total_steps:,}", 100 * (step + 1) / args.total_steps, rate,
                     step + 1 - step_last, step >= learning_starts, games, remaining / 3600)
            t_last, step_last = now, step + 1

    path = os.path.join(run_dir, "final.pt")
    torch.save({"model": q_net.state_dict(), "optimizer": optimizer.state_dict(), "step": args.total_steps}, path)
    log.info("Saved %s", path)
    log.info("Done! %d steps in %.2f h", args.total_steps - start_step, (time.time() - t0) / 3600)


if __name__ == "__main__":
    main()
