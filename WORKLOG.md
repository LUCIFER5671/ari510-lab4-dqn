# ARI 510 Lab 4 (DQN) Work Log

## 2026-11-28: Project setup

- **Tried:** Created the project repo, copied in the handout (`ARI410-510_Lab4-1.pdf`) and starter notebook (now `notebooks/lab4.ipynb`), and read both. Set up folders (`notebooks/ scripts/ videos/ plots/ results/ report/`) and a `.gitignore` for `*.pt`, venvs, `__pycache__`, `.ipynb_checkpoints`.
- **Environment:** Python 3.11 venv (`.venv`). Installed PyTorch 2.11.0 from the cu128 index (CUDA 12.8 is required for the RTX 5060 / Blackwell), then swig, `gymnasium[atari,box2d]` 1.4.0, ale-py 0.12.1, `imageio[ffmpeg]`, matplotlib, pandas, jupyter, nbconvert, ipykernel. Froze the result to `requirements.txt`, with an `--extra-index-url` line so the `+cu128` torch pin resolves.
- **Verified:** `scripts/verify_env.py` shows `torch.cuda.is_available() == True` on an NVIDIA GeForce RTX 5060 Laptop GPU. CartPole-v1, LunarLander-v3 and PongNoFrameskip-v4 all create, reset and step without errors.
- **Broke / figured out:** Nothing broke. Notes for later: the starter notebook is written for Colab/Kaggle (it has `!pip install` cells and tries to mount Google Drive, falling back to a local `lab4/` folder), so running it locally will need small path tweaks. Pong is the long run: the notebook is set to 1M steps (the handout asks for at least 1M) and saves a checkpoint every 100k steps.

## 2026-11-28: GitHub repo

- **Tried:** Creating the GitHub repo with `gh`, as planned.
- **Broke:** `gh` (and winget) aren't installed on this laptop, so the repo couldn't be created from the terminal.
- **Figured out:** Created the repo on github.com instead: public, with no README/.gitignore/license so the first push wouldn't conflict. Then `git push` worked with the existing VS Code / Git Credential Manager login. Renamed the branch `master` to `main` to match GitHub's default. Commits carry only my name.

## 2026-11-28: Pong (Part 3) set up to run locally

- **Tried:** Made `notebooks/pong_local.ipynb` from the Part 3 cells of `lab4.ipynb`. Changes: `TOTAL_STEPS = 2_000_000`, results go to the repo's `results/` (so `RUN_DIR = results/pong`) instead of Google Drive, and videos are recorded at 200k / 500k / 1M plus final. I also switched the install cell from `!pip` to `%pip` so it installs into the notebook's kernel, and registered the `.venv` as a Jupyter kernel (`ari510-lab4`). The algorithm and every other setting are unchanged.
- Exported the training to `scripts/pong_train.py` (same algorithm and settings). It logs to `results/pong/train.log`, writes `scores.csv` and `random_score.txt`, saves checkpoints every 100k steps, and accepts `--resume`. It refuses to start fresh over existing checkpoints unless given `--overwrite`, so a 2M run can't be wiped by accident. `scripts/pong_launch.ps1` starts it as a detached process (through WMI, so closing VS Code doesn't kill it), and the script calls `SetThreadExecutionState` to keep Windows from sleeping while it runs.
- **Broke:** The first smoke test crashed with `No module named 'cv2'`: gymnasium's `AtariPreprocessing` needs OpenCV, which `gymnasium[atari]` doesn't install. The earlier env check missed this because it only created the raw env, not the preprocessed one. Fixed with `pip install opencv-python` and updated `requirements.txt`.
- **Smoke test (5,000 steps, learning from step 1,000):** ran on cuda (RTX 5060). About 860 steps/sec during random warm-up and about 470-500 steps/sec with gradient steps running. Checkpoints saved correctly, `--resume` picked up from `checkpoint_5000` and appended to `scores.csv`. Estimate for 2M steps: about 1.2 h at the smoke-test speed, realistically 1.5-2 h. Later in training the agent does a network forward pass on almost every step (epsilon reaches 0.01), and the full 3.5 GB replay buffer may page because free RAM is low (~0.5 GB available with VS Code/Edge open).
- **Launched** the full 2M-step run in the background at 02:22.
