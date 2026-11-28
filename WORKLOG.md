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
