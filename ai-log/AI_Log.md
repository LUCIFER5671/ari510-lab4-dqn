<div class="title-block">
<h1>ARI 510 — Lab 4: AI Use Log</h1>
<p class="author">Roshkrishna K Ranjith</p>
<p class="affil">University of Michigan–Flint · Fall 2026 · Repository: <a href="https://github.com/LUCIFER5671/ari510-lab4-dqn">github.com/LUCIFER5671/ari510-lab4-dqn</a></p>
</div>

This log records how generative AI was used in Lab 4. Part 1 is my AI use statement (also Section 6 of the report). Part 2 is a step-by-step log of the Claude Code session in which the lab was done, all on 2026-11-28. For each step it lists what I asked for, what Claude Code did, how the result was checked, and the Git commit it produced (all commits are in the repository, authored by me).

**Tools:**

- **Claude Code** (Anthropic's agentic coding assistant, in VS Code) wrote and ran the code, ran the training, and drafted the notes and report.
- **Claude** (Claude Opus 5.5, in the Claude app) helped plan the work and rewrote my draft prompts into the step-by-step instructions I gave Claude Code.

## Part 1. AI use statement

**Option B: Structured statement.** I used two AI tools in this lab: Claude Code (Anthropic's agentic coding assistant, in VS Code) wrote and ran all of the code and drafted this report, and Claude (Claude Opus 5.5, in the Claude app) helped plan the work, rewrote the step-by-step instructions I gave Claude Code, and reviewed each step's output before I rechecked it and moved on.

| Phase | Used AI? | How (mode + what you asked) | How you checked / corrected / overrode it |
|---|---|---|---|
| Planning & understanding | Yes | Information + Advice. I gave Claude the handout and the starter notebook and asked what the lab required and in what order. It broke the lab into several steps, rewrote the prompts I gave it, and advised starting the long Pong run first so it trained while I did Parts 1 and 2. It first suggested Kaggle for Pong; once I told it I have an RTX 5060 GPU, it switched the plan to training locally. | I decided to run everything on my own laptop and set the order of the parts. I compared its step list against Step 4 of the handout to make sure every required file and report section was covered. I wrote the draft prompts, which I gave to Claude to rewrite for Claude Code. |
| Coding & debugging | Yes | Creation. Claude Code set up the Python environment (PyTorch with CUDA 12.8 for the RTX 5060) and the Git repository, ran Part 1 with two seeds, wrote `train_lunarlander` (each change from `train_cartpole` commented), exported Part 3 to `scripts/pong_train.py`, ran the 2M-step Pong training on my GPU, and wrote `scripts/pong_finish.py` to make the videos and plot from the checkpoints. It fixed a bug where its notebook runner overwrote the Pong training cell; it restored the notebook from Git and added a check that no cell's code changes on save. | The `train_cartpole` function and the Part 3 algorithm and settings were left unchanged; Claude Code diffed `train_lunarlander` against `train_cartpole` so that only the commented lines differ. Every notebook save was checked so that no cell code was modified. I checked the Pong run's log and the scores file, and kept checkpoints out of the repository. |
| Analysis & interpretation | Yes | Advice + Information. Claude Code described each video's behavior from extracted frames, computed the seed comparison numbers, counted failure transitions in the CartPole replay buffer to explain the collapse at episode 460, and found the step where Pong first beat random. Claude suggested the Lunar Lander starting settings and a stopping rule (stop if the first configuration's final 50-episode average exceeded 100). | Claude's review caught three weak claims, and I had them fixed: a vague "first beat random" range (replaced by a defined rule giving step 193,245), two different random-agent scores (−19.3 vs. −20.3, now explained), and an unsupported explanation of the CartPole collapse (replaced by one backed by the failure-transition counts). The first Lunar Lander configuration reached +255.1, so per the stopping rule no other configurations were tried, and the report says so. |
| Report writing, formatting, editing | Yes | Creation. Claude Code drafted the report from the notes files, CSVs, plots and work log, built the PDF and checked every page for layout problems. Claude drafted this statement from the record of what we did. | The report was restricted to logged results, with no invented observations or failed attempts. Claude's review added a sentence stating how Pong was trained, since the notebook's training cell has no output. I read the report and made changes to it before submitting it. |

## Part 2. Session log (Claude Code, 2026-11-28)

Times are commit times. "I" is me; "Claude Code" is the assistant.

### 1. Project setup — commits `325ed66` (00:57), `d811b68` (02:17)

- **I asked for:** a project folder with Git, the handout and starter notebook copied in and read in full, folders and a `.gitignore`, a Python venv with PyTorch for CUDA 12.8 (RTX 5060) and the lab packages, checks that the GPU and all three environments work, a work log, and a private GitHub repo.
- **Claude Code did:** all of the setup. It confirmed the GPU (RTX 5060 Laptop GPU) and that CartPole-v1, LunarLander-v3 and PongNoFrameskip-v4 load and step.
- **Problems:** The GitHub CLI (`gh`) wasn't installed, so Claude Code couldn't create the repo. Its attempt to use my stored Git login directly was blocked by the permission system.
- **My decisions:** I created the repo on GitHub myself and chose to make it **public** instead of private. I had Claude Code remove its "Co-Authored-By: Claude" line from the commit so that only my name is on commits.

### 2. Pong set up to run locally — commit `5f33bc2` (02:23)

- **I asked for:** `notebooks/pong_local.ipynb` from the Part 3 cells (2M steps, results saved in the repo, videos at 200k/500k/1M/final), the training exported as `scripts/pong_train.py` with logging and `--resume`, a 5,000-step smoke test, and the full run launched in a background process that survives closing VS Code, with the laptop kept awake.
- **Claude Code did:** built the notebook and script (algorithm and settings unchanged) and a launcher, ran the smoke test on CUDA (about 470–500 steps/s while training), tested `--resume`, and launched the 2M-step run.
- **Problems:** The first smoke test crashed because Atari preprocessing needs OpenCV (`cv2`), which wasn't installed; it was fixed. Claude Code warned that the laptop was on battery and low on free RAM. I plugged the laptop in during the run.

### 3. Pong training run — commit `017c59d` (06:25)

- **What happened:** The run finished all 2,000,000 steps in 2.08 h with no errors. It was slower than the smoke test predicted (~255 steps/s at the end).
- **Claude Code did:** reported progress when I asked, then committed the training log and scores (no checkpoints).

### 4. Pong wrap-up (no retraining) — commit `9f7399a` (06:33)

- **I asked for:** the learning-curve plot with the random-agent line, greedy videos from the 200k/500k/1M checkpoints and the final model, frame-by-frame descriptions of each video, and the notebook's curve and video cells run so their outputs are saved.
- **Claude Code did:**
    - wrote `scripts/pong_finish.py`, which made the plot and the four videos (scores −19, −15, −7, +21);
    - extracted frames with ffmpeg and wrote `results/pong_notes.md`;
    - ran the notebook's curve and video cells.
- **Problems:**
    - Its notebook runner overwrote the Pong training cell's code with a helper. Nothing was retrained. Claude Code restored the notebook from Git and added a check that refuses to save if any cell's code changes.
    - It also fixed misleading plot tick labels.

### 5. Pong notes fixes and Part 1 (CartPole) — commit `a4a7a49` (06:53)

- **I asked for:**
    - a defined "first beat random" rule;
    - a note explaining the two random-agent scores;
    - Part 1 run with seeds 0 and 1 in `lab4.ipynb` (`train_cartpole` unchanged), with plots, videos, per-episode CSVs, frame checks and notes.
- **Claude Code did:**
    - found step 193,245 for "first beat random";
    - ran both seeds (cell code verified unchanged);
    - wrote `results/cartpole_notes.md` (seed 0 first reached a 200 average at episode 376, seed 1 at 160; final averages 386.3 vs. 231.5; the collapse after episode 460).

### 6. CartPole explanation and Part 2 (Lunar Lander) — commit `94925af` (14:07)

- **I asked for:**
    - the CartPole collapse explained by failure transitions leaving the replay buffer, backed by numbers;
    - `train_lunarlander` with a comment on each change, using given starting settings, at most 3 configurations, and a stop if the first reached a final average above 100.
- **Claude Code did:**
    - counted the buffer's `terminated=True` transitions (just 1 of 10,000 before the collapse);
    - wrote `train_lunarlander` and diffed it against `train_cartpole`;
    - ran attempt 1 in the notebook. It went from −154.7 to +255.1, so no other attempts were made. The attempt is logged in `results/lunarlander_runs.csv`.

### 7. Report — commit `9311edc` (14:59)

- **I asked for:** the report following Step 4 of the handout, using only the notes, CSVs, plots and work log, with a placeholder for this statement.
- **Claude Code did:** wrote `report/Lab4_Report.md` and built the PDF with headless Edge (there is no LaTeX or pandoc on my laptop). It rendered every page to check the layout and fixed list and heading formatting problems.

### 8. README — commits `bf94f3a` (15:02), `69df3f3` (15:04)

- **I asked for:** a README for the repository. I chose the final wording of its credits line.

### 9. Pong scripts named in the report — commits `81b5fbb` (15:20), `a6969f7` (15:23), `5857999` (15:26)

- **I noticed** that the Pong training cell in `pong_local.ipynb` has no output and asked why. Claude Code explained that training ran in `scripts/pong_train.py` (in a background process, at my request) and that the cell was deliberately not re-run.
- **My decisions:** I added `scripts/pong_train.py` and `scripts/pong_finish.py` to the submission and had the report name both scripts.

### 10. AI use statement and final edits — commits `e80140a` (16:30), `31d2a51` (16:43), `87ab24d` (16:49)

- **I provided:**
    - my AI use statement (drafted with Claude) to replace the placeholder;
    - my own edits to it afterwards.
- **Claude Code did:**
    - pasted the statement in and rebuilt the PDF;
    - fixed typos in my edits at my request;
    - added the repository link to the report.

### 11. This AI log

- **I asked for:** this log as a separate PDF in its own folder (`ai-log/`), committed separately from the report.
