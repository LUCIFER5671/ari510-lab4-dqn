# Deep Q-Network (DQN): CartPole, Lunar Lander, and Pong

ARI 510 Lab 4 (Deep Reinforcement Learning), University of Michigan–Flint, Fall 2026.
Author: Roshkrishna K Ranjith.

One DQN algorithm, written in PyTorch and trained on three games of increasing difficulty: epsilon-greedy exploration, a replay buffer, a target network, and the Q-learning target.

| Game | Agent sees | Training | Result |
|---|---|---|---|
| CartPole-v1 | 4 numbers | 600 episodes, 2 seeds | Final 50-episode average 386.3 (seed 0) and 231.5 (seed 1); max is 500 |
| LunarLander-v3 | 8 numbers | 800 episodes (18.5 min) | 50-episode average −154.7 → **+255.1** (200 = solved, reached at episode 410) |
| Pong (Atari) | 4 × 84 × 84 pixels | 2M steps (2.08 h) | 20-game average **+17.95** vs. −19.3 for a random agent; 22 games won 21–0 |

Everything was trained locally on an NVIDIA RTX 5060 laptop GPU.

## Results

<p align="center">
<img src="plots/cartpole_seeds.png" width="32%" alt="CartPole learning curves, seeds 0 and 1">
<img src="plots/lunarlander.png" width="32%" alt="Lunar Lander learning curve">
<img src="plots/pong.png" width="32%" alt="Pong learning curve with random-agent line">
</p>

**CartPole.** The agent learned to balance the pole for the full 500 steps. The two seeds differed a lot: seed 1 reached a 200 average 216 episodes earlier than seed 0. Both runs also collapsed after peaking. Counting the transitions in the replay buffer explains why: the 10k buffer had only **1 failure transition out of 10,000** just before seed 0's collapse, so the agent had nothing left that showed it what failure looks like.

**Lunar Lander.** I adapted the CartPole code (bigger buffer, slower exploration decay, lower epsilon floor, smaller learning rate), and the first configuration solved the task. The final agent brakes with the main engine, touches down gently on the pad at about step 140, and comes to rest.

**Pong.** The agent learned from raw pixels. For the first 150k steps it did worse than random (it parked the paddle at a wall). It first beat random at step 193,245, played real rallies by 1M steps, and ended up winning 21–0 with a single repeated shot: it hits the ball with the top edge of the paddle, sending it fast and steep past the opponent.

**Videos:** [`videos/`](videos). These include the CartPole agent at episodes 0, 200 and 400 and at the end; the Lunar Lander agent at episodes 0 and 400 and at the end; and Pong at 200k, 500k and 1M steps and at the end.

The full write-up is [`report/Lab4_Report.pdf`](report/Lab4_Report.pdf). The detailed notes behind it are in [`results/`](results).

## Repository layout

```
notebooks/
  lab4.ipynb            Parts 1-2: CartPole (train_cartpole) and Lunar Lander (train_lunarlander), with outputs
  pong_local.ipynb      Part 3: Pong, set up to run locally, with curve and video outputs
scripts/
  verify_env.py                 Check CUDA and that the three environments load
  pong_train.py                 Pong training as a standalone script (logging, checkpoints, --resume, keeps Windows awake)
  pong_launch.ps1               Start pong_train.py detached from the editor (-Resume to continue)
  pong_finish.py                Pong plot + checkpoint videos from a finished run
  run_cartpole_notebook.py      Run Part 1 of lab4.ipynb and save outputs (verifies no cell's code changes)
  lunarlander_src.py            Source of train_lunarlander (shared by the notebook and tuning runs)
  run_lunarlander_notebook.py   Run Part 2 of lab4.ipynb, save outputs, log the attempt
  run_pong_notebook_outputs.py  Save pong_local.ipynb's curve/video outputs without retraining
  build_report.py               Build the report PDF from Markdown
results/                Per-episode/per-game scores (CSV), training logs, notes for each game
plots/                  Learning curves
videos/                 Agent videos (mp4)
report/                 Lab4_Report.md (source) and Lab4_Report.pdf
ai-log/                 AI_Log.md (source) and AI_Log.pdf: AI use statement and session log
WORKLOG.md              Dated log of what was tried, what broke, and what was figured out
```

Model checkpoints (`*.pt`) are not in the repo; they're large.

## Setup

These commands are for Windows (Git Bash); on Linux or macOS, use `.venv/bin/python`. Python 3.11.

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt   # includes the CUDA 12.8 PyTorch build
.venv/Scripts/python scripts/verify_env.py                # should report your GPU and load all three games
```

`requirements.txt` pins PyTorch's CUDA 12.8 build, which RTX 50-series (Blackwell) GPUs need. For a CPU-only machine, install `torch` from PyPI instead. CartPole and Lunar Lander run fine on a CPU; Pong is much slower.

## Reproducing

- **CartPole and Lunar Lander:** open `notebooks/lab4.ipynb` with the `.venv` kernel and run Parts 1 and 2. Or run `scripts/run_cartpole_notebook.py` and `scripts/run_lunarlander_notebook.py --attempt 1`.
- **Pong (several hours on a GPU):**
  ```bash
  .venv/Scripts/python scripts/pong_train.py            # 2M steps into results/pong/
  .venv/Scripts/python scripts/pong_train.py --resume   # continue from the latest checkpoint
  .venv/Scripts/python scripts/pong_finish.py           # plot + videos once training is done
  ```
  On Windows, `powershell -ExecutionPolicy Bypass -File scripts\pong_launch.ps1` runs training in the background so it survives closing the editor. Progress goes to `results/pong/train.log`.

Runs are seeded, but GPU training isn't bit-for-bit deterministic, so expect similar rather than identical curves.

## Credits

The starter notebook (the DQN for CartPole, and the Atari preprocessing, network and training loop for Pong) was provided by the course. The Lunar Lander adaptation, local Pong setup, scripts, experiments, and analysis are my own work for this lab.
