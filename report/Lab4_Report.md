<div class="title-block">
<h1>ARI 510 — Lab 4: Deep Reinforcement Learning</h1>
<p class="author">Roshkrishna K Ranjith</p>
<p class="affil">University of Michigan–Flint · Fall 2026</p>
</div>

All three parts use the same DQN from the starter notebook: epsilon-greedy exploration, a replay buffer, a target network, and the Q-learning target. Everything was run locally on an RTX 5060 laptop GPU. Code: `notebooks/lab4.ipynb` (Parts 1–2) and `notebooks/pong_local.ipynb` (Part 3). Repository (code, videos, logs and notes): <https://github.com/LUCIFER5671/ari510-lab4-dqn>.

## 1. CartPole

`train_cartpole` was run unchanged with its default settings (600 episodes, learning rate 1e-3, buffer 10,000, batch 32, target network synced every 500 steps, epsilon 1.0 × 0.99 per episode down to 0.1), once with seed 0 (with videos) and once with seed 1.

<figure>
<img src="../plots/cartpole_seeds.png" alt="CartPole learning curves for seeds 0 and 1">
<figcaption><b>Figure 1.</b> CartPole reward (20-episode moving average) for seed 0 and seed 1, same settings.</figcaption>
</figure>

### Q1. Start vs. final video

**Episode 0 (80 steps).** The pole leans to the right and keeps leaning further for the whole episode. The cart creeps right underneath it but never makes a correction, so the pole tips past the angle limit after 80 steps. The cart is still well inside the track at that point.

**Final (500 steps, the maximum).** The pole stays almost vertical for the entire episode, which ends on the time limit rather than a failure. The only visible motion is small wobbles, each corrected immediately with a small push. The cart drifts a little left of center early on and then holds its position.

**What changed:** the agent went from pushing in a way that lets the pole fall to one side, to making constant small corrections that keep it balanced, and it also stopped the cart from drifting. The episode-200 video lasted 101 steps; the episode-400 video already reached 500.

### Q2. Comparing the two seeds

| | Seed 0 | Seed 1 |
|---|---|---|
| First episode with a 50-episode average ≥ 200 | 376 | 160 |
| Best 50-episode average | 446.9 (ep. 462) | 386.5 (ep. 376) |
| Final 50-episode average (eps. 550–599) | **386.3** | **231.5** |
| Episodes reaching 500 | 85 | 111 |

The only difference between the two runs is the random seed, yet seed 1 reached a 200+ average **216 episodes earlier**. Meanwhile, seed 0 sat on a plateau of about 100–190 from roughly episode 120 to 370. Seed 1 was ahead for most of training (283 vs. 154 at episode 349), but seed 0 had the higher peak and finished 155 points higher, only because seed 1 happened to be in a dip at episode 599. A single run could support either "this setting learns CartPole by episode 160" or "it needs 376 episodes". Comparing settings or algorithms fairly needs several seeds and a comparison over the whole curve, not one number at one episode.

### Q3. A drop after rising

**Seed 0, episodes ~455–550.**

- **The peak:** 23 of the 25 episodes from 435 to 459 were perfect 500s (20-episode average 492.9 at episode 454).
- **The collapse:** at episode 460 rewards fell to 159, 109, 143, 74, 33, …, and the 20-episode average reached **132.4 at episode 549**.
- **The recovery:** it was back to **436.1 by episode 571**.
- Seed 1 shows the same pattern: 378.8 at episode 450 fell to 94.7 at episode 543, then recovered to 390.2 by episode 593.

**Explanation.** A 500-step episode ends on the time limit, which the code stores as `terminated=False`, so a perfect episode adds no failure transitions to the buffer. Once the agent does well, the 10,000-transition buffer fills with near-perfect episodes and the failure transitions (`terminated=True`) get pushed out. With no failures left to learn from, the Q-values for risky states (pole leaning, cart near an edge) drift upward unchecked. Each target-network sync then bakes those inflated values into the targets, and performance collapses until new failures refill the buffer. Counting backwards 10,000 steps from each point in seed 0's run:

| After episode | Buffer holds episodes | `terminated=True` transitions in buffer |
|---|---|---|
| 419 | 393–419 | 13 |
| 439 | 418–439 | 3 |
| **459** (just before the collapse) | 439–459 | **1 of 10,000** |
| 470 (collapsing) | 441–470 | 12 |
| 500 | 454–500 | 42 |
| **549** (bottom) | 492–549 | **58** |
| 571 (recovered) | 546–571 | 11 |

The perfect stretch (episodes 435–459, 11,907 steps) included about 23 target syncs with almost no failures in the buffer to correct the values being copied. The collapse began right after the last failure washed out. The slump's own failures refilled the buffer to 58, and the agent recovered.

## 2. Lunar Lander

### What changed from CartPole, and why

`train_cartpole` was copied into `train_lunarlander`. The network and algorithm are unchanged, and the network's input and output sizes adapt automatically because they are read from the environment (8 inputs and 4 actions, vs. 4 and 2 for CartPole). Each change is marked `CHANGED` with a comment in the notebook.

| Setting | CartPole | Lunar Lander | Why |
|---|---|---|---|
| Environment | `CartPole-v1` | `LunarLander-v3` | The task |
| Episodes | 600 | 800 | Harder task; it took ~410 episodes just to reach a 200 average |
| Replay buffer | 10,000 | 100,000 | Episodes last up to 1000 steps, so 10k would hold only ~10–20 of them. A bigger buffer keeps rare landings and crashes around, which is what CartPole's small buffer lost before its collapse |
| Batch size | 32 | 64 | Rewards are much noisier (shaping every step, ±100 at the end); larger batches average that out |
| Learning rate | 1e-3 | 5e-4 | Smaller, steadier updates for the larger, noisier reward scale |
| Target sync | 500 steps | 1000 steps | Steadier targets for a longer, harder task |
| Epsilon decay | 0.99 | 0.995 | Explore for longer: 0.99 reaches its floor by episode ~230; with 0.995, epsilon was still 0.135 at episode 400 |
| Epsilon floor | 0.1 | 0.01 | Landing needs precise control at the end; 10% random engine firing near the ground would keep causing crashes |
| Videos | eps. 0/200/400/final, ≤ 500 steps | eps. 0/400/final, ≤ 1000 steps | Lunar Lander episodes can last 1000 steps |
| Discount γ | 0.99 | 0.99 | Unchanged |

### What else was tried

My plan allowed up to three configurations, stopping if the first one reached a final 50-episode average above 100. **The first configuration (the settings above) reached +255.1, so no further attempts were needed, and there is no failed configuration to report.** I did not try the CartPole settings unchanged, and I didn't expect them to work, for these reasons:

- **Buffer:** a 10k buffer would hold only about 10–20 Lunar Lander episodes. CartPole showed that a small buffer can lose all its failure examples.
- **Epsilon floor:** 0.1 means one random engine firing in ten, which is a problem exactly when precise control matters most, near the ground.
- **Epsilon decay:** 0.99 would stop exploring by episode ~230, which is early for an 8-dimensional task.
- **Learning rate:** 1e-3 is aggressive for Lunar Lander's larger, noisier rewards.

<figure>
<img src="../plots/lunarlander.png" alt="Lunar Lander learning curve">
<figcaption><b>Figure 2.</b> Lunar Lander reward (20-episode moving average), seed 0, 800 episodes (18.5 min).</figcaption>
</figure>

**Result.** The 50-episode average rose from **−154.7** (episodes 0–49) to **+255.1** (episodes 750–799), with a best of 265.2. It first reached 0 at episode 214 and 200 ("solved") at episode 410. Of the last 50 episodes, 48 scored 200 or more.

**Final video.** The lander starts at the top center and is pushed slightly right. From about step 40 it fires the main engine in short bursts to slow its fall, but it doesn't fully cancel the sideways drift, so it descends over the right flag. It **touches down gently on the pad just inside the right flag at about step 140**, upright except for a slight tilt, with both legs down. It shuffles a little left with small side-engine puffs, then sits still until the episode ends at **step 255, when it comes to rest**. It lands; it does not hover or crash. For comparison, the episode-0 agent never fires an engine: it free-falls and crashes next to the left flag after 66 steps.

**Weak spots.**

- The average stayed negative until episode 214.
- After solving, there was a dip around episodes 690–720 (20-episode average down to 178).
- One of the last 50 episodes still crashed (−326).
- In the final video it corrects the sideways drift late, so it touches down near the edge of the pad instead of the center.
- There was no CartPole-style collapse, but this is a single seed.

## 3. Pong

The notebook's Pong settings were used unchanged except for training length: **2,000,000 agent steps** (2.08 h). Pong was trained with `scripts/pong_train.py`, the Part 3 code exported with the algorithm and settings unchanged; only paths, the step count, logging and a `--resume` option were added. The checkpoint videos and `plots/pong.png` were made with `scripts/pong_finish.py`. `notebooks/pong_local.ipynb` holds the curve and video outputs, so its training cell has no output. The random agent averaged **−19.3** over 3 games, measured at the start of the run. (The notebook's own random-agent cell reran 3 unseeded games when its outputs were saved and got −20.3; this report uses −19.3.)

<figure>
<img src="../plots/pong.png" alt="Pong learning curve">
<figcaption><b>Figure 3.</b> Pong training scores: per-game (faint), 20-game rolling average, and the random agent (−19.3, dashed).</figcaption>
</figure>

### Checkpoint videos

Each video is one full greedy game (epsilon = 0) with the same reset seed. The agent is the green paddle on the right.

#### 200k steps: −19 (won 2, lost 21)

- **Behaviour:** The paddle moves constantly, but in big sweeps from wall to wall rather than following the ball. It is pinned against a wall in about 37% of frames, often the bottom one.
- **Points:** Most points end in about 35 frames, the fastest possible: the ball goes straight past. Its two points came from sweeps that happened to cross the ball's path, after which the opponent missed.
- **Struggles:** It doesn't follow the ball, and it treats the walls as resting places.

#### 500k steps: −15 (won 6, lost 21)

- **Behaviour:** The paddle now visibly moves toward the ball as it approaches and returned it twice in one point. It spends less time at the walls (21% of frames).
- **Change from 200k:** Points last much longer (median 95 frames vs. 35), because it returns the ball instead of letting the first shot through.
- **Struggles:** Timing and fine positioning. It is often slightly late or off on steep shots, and it drifts away between shots, so sharp angles catch it out of position.

#### 1M steps: −7 (won 14, lost 21)

- **Behaviour:** It rallies. The opponent returned the ball 31 times and the agent about 25; one point lasted 644 frames.
- **Change from 500k:** It returns the ball consistently enough to trade shots, and it took several points in a row from 5–4 down.
- **Struggles:** It still swings out to the walls between hits and loses fast, steep balls when it's on the wrong side. It wins by outlasting the opponent, not with a deliberate shot.

#### Final (2M steps): +21 (won 21, lost 0)

- **Behaviour:** Every point takes 91–95 frames, because the agent plays the same sequence every time:
    1. It parks the paddle against the bottom wall.
    2. It rises to meet the opponent's return.
    3. It hits the ball with the **top edge of the paddle**, sending it back fast and steep off the top wall.
    4. The ball comes down past the opponent's paddle, which can't get there in time.
- **Change from 1M:** Long rallies were replaced by one shot that wins outright.
- **Struggles:** It is perfect here but narrow. It parks instead of covering the court, which suggests it is exploiting a predictable pattern in the built-in opponent more than playing general Pong. Training games over the last 250k steps still averaged +17.9, not +21.

### When did it first beat random?

**Step 193,245 (game #191)** is the first point where the 20-game average rises above −19.3 and stays there for at least the next 20 games. Epsilon had already reached its 0.01 floor at 150k steps, so this is the greedy policy itself improving. Before that, the agent was slightly *worse* than random (−20.5 over the first 150k steps), because early greedy actions parked the paddle against a wall, which loses faster than random wiggling.

The 200k video (~7k steps later) shows what changed. The paddle still mostly sweeps between the walls, but it now gets into the ball's path *sometimes* and wins the occasional point, which a random agent almost never does. It was clearly better than random from about 445k steps (20-game average above −15), won its first game at about 1.01M steps, and turned positive on average at about 1.21M. The biggest jump, from about −10 to about +15, came between 1M and 1.3M steps.

| Training steps | Games | Avg score | Best game |
|---|---|---|---|
| 0–250k | 218 | −20.0 | −11 |
| 250k–500k | 77 | −15.4 | −8 |
| 500k–750k | 56 | −13.8 | −2 |
| 750k–1M | 49 | −10.5 | −2 |
| 1M–1.25M | 49 | −1.3 | +19 |
| 1.25M–1.5M | 85 | +14.0 | +21 |
| 1.5M–1.75M | 96 | +16.5 | +21 |
| 1.75M–2M | 100 | +17.9 | +21 |

The final 20-game average was **+17.95 vs. −19.3 for random**. There were **22 games won 21–0** during training, the first at about 1.31M steps.

## 4. Comparing the three games

| | CartPole | Lunar Lander | Pong |
|---|---|---|---|
| What the agent sees | 4 numbers | 8 numbers | 4 × 84 × 84 grayscale pixels (4 stacked frames) |
| Actions | 2 | 4 | 6 |
| Network | MLP, 2 × 128 hidden | same MLP | DQN-paper CNN (3 conv + 512 FC) |
| Training | 600 episodes (a few minutes) | 800 episodes (18.5 min) | 2,000,000 steps (2.08 h) |
| Replay buffer | 10,000 | 100,000 | 100,000 (stored as bytes) |
| Exploration | ×0.99 per episode, floor 0.1 | ×0.995 per episode, floor 0.01 | linear per step, 1.0 → 0.01 over 150k steps |
| Warm-up / rewards | none / raw | none / raw | 50k random steps first / clipped to −1, 0, +1 |

**What the agent sees.** CartPole and Lunar Lander hand the agent the physical state directly, so a small fully connected network is enough. Pong gives only pixels: the agent must first learn *where* the ball and paddles are, and *which way the ball is moving*. That's why the network is convolutional, and why four frames are stacked (a single frame has no velocity). Nothing useful happened for the first ~190k steps, while the same algorithm learned CartPole in a few hundred episodes.

**Why each game was harder than the last, from my runs:**

- **CartPole → Lunar Lander:** Episodes are up to twice as long, there are twice as many actions, and the reward is noisy and shaped. CartPole's small buffer caused a collapse even in the easy game (Section 1, Q3), so Lunar Lander got a 10× larger buffer. Its finer control at landing is why exploration had to decay more slowly and to a much lower floor. It needed ~410 episodes to solve, against CartPole's 160–376 to reach a 200 average.
- **Lunar Lander → Pong:** On top of learning from pixels, Pong's reward is sparse and delayed (only when a point ends), and an early policy can lose every point. My run spent its first 150k steps *worse* than random. The **warm-up** of 50k random steps fills the buffer with varied experience before any learning. **Reward clipping** keeps gradient sizes consistent. The **100k-transition buffer** of 4 × 84 × 84 states is why the pixels are stored as bytes: about 3.5 GB as bytes vs. ~11 GB as float32. Exploration decays **per step** rather than per episode, because early Pong games are short losses and per-episode decay would end exploration too quickly. The payoff took 1M+ steps: positive scores only after ~1.21M, the opposite of CartPole, where the agent went from nothing to 500-step episodes within a few hundred episodes.

## 5. Challenges and lessons learned

These come from my work log, roughly in order.

- **The environment check passed, but training still crashed.** The first Pong smoke test failed with `No module named 'cv2'`: gymnasium's `AtariPreprocessing` needs OpenCV, and `gymnasium[atari]` doesn't install it. My earlier check only created the raw Pong environment, not the preprocessed one. *Lesson: test the exact code path you'll run, not a simpler stand-in. A 5,000-step smoke test caught this in seconds instead of hours into a run.*
- **The Pong run's speed estimate was wrong by almost 2×.** The smoke test ran at ~470–500 steps/s, predicting ~1.2 h for 2M steps. The real run slowed to ~255 steps/s and took 2.08 h. Once the agent stopped exploring, it ran the network on almost every step, and the full 3.5 GB replay buffer competed for very little free RAM. The laptop was also on battery when I launched it and was plugged in partway through; it would not have lasted the run. *Lesson: a short test can't measure late-training costs, so leave margin, and check power before a multi-hour job.*
- **My notebook runner overwrote the training cell.** To save the Pong notebook's curve and video outputs without retraining, I ran those cells plus a small helper in place of the training cell. `nbclient` writes each executed cell back into the notebook at the index it's given, so the helper's two lines **replaced the training loop's code**. Nothing was retrained, but the notebook was wrong. I restored it from git and changed the runner to run the helper as a temporary cell at the end. I also added a check that refuses to save if any cell's code changed. That check then guarded the CartPole and Lunar Lander runs, which saved with all 30 cells verified. *Lesson: tools that "just execute" can still edit; verify the artifact, not only the exit code.*
- **Diagnosing the CartPole collapse.** My first explanation was vague ("forgetting"). Counting the actual `terminated=True` transitions in the 10k buffer showed it dropping to **1 of 10,000** right before the collapse at episode 460, then refilling to 58 at the bottom before recovery (Section 1, Q3). *Lesson: a mechanism you can count is more convincing than a mechanism you can only describe.* It also changed my Lunar Lander settings: the 100k buffer is partly a response to this.
- **Pong's early wall-parking phase.** For the first 150k steps the 20-game average (−20.5) was *below* random (−19.3); the early greedy policy parked the paddle at a wall. *Lesson: a learning curve below the random baseline early on isn't necessarily a bug; the first greedy policy can be worse than random.* It also meant "first beat random" needed a definition: I used the 20-game average staying above −19.3 for 20 games, which gave step 193,245.
- **Reading the videos with numbers, not just watching.** A frame-by-frame return counter said the final Pong agent hit the ball only ~9 times in a 21–0 game, which made no sense. The ball moves too fast between frames for the counter, and frame strips settled it. The giveaway was that every point took **91–95 frames**: the agent was repeating one exploit shot, not playing rallies. *Lesson: a suspiciously regular statistic is a clue about behaviour.*
- **Small reporting bugs.** The Pong plot's tick labels rounded 1.25M to "1.2M" (a `.2g` format), and the notebook's random line (−20.3) differs from the run's (−19.3) because it reran unseeded games. Both are fixed or explained above. *Lesson: check figures and baselines as carefully as the training code.*

## 6. Generative AI use statement

**Option B: Structured statement.** I used two AI tools in this lab: Claude Code (Anthropic's agentic coding assistant, in VS Code) wrote and ran all of the code and drafted this report, and Claude (Claude Opus 5.5, in the Claude app) helped plan the work, rewrote the step-by-step instructions I gave Claude Code, and reviewed each step's output before I rechecked it and moved on.

| Phase | Used AI? | How (mode + what you asked) | How you checked / corrected / overrode it |
|---|---|---|---|
| Planning & understanding | Yes | Information + Advice. I gave Claude the handout and the starter notebook and asked what the lab required and in what order. It broke the lab into several steps, rewrote the prompts I gave it, and advised starting the long Pong run first so it trained while I did Parts 1 and 2. It first suggested Kaggle for Pong; once I told it I have an RTX 5060 GPU, it switched the plan to training locally. | I decided to run everything on my own laptop and set the order of the parts. I compared its step list against Step 4 of the handout to make sure every required file and report section was covered. I wrote the draft prompts, which I gave to Claude to rewrite for Claude Code. |
| Coding & debugging | Yes | Creation. Claude Code set up the Python environment (PyTorch with CUDA 12.8 for the RTX 5060) and the Git repository, ran Part 1 with two seeds, wrote `train_lunarlander` (each change from `train_cartpole` commented), exported Part 3 to `scripts/pong_train.py`, ran the 2M-step Pong training on my GPU, and wrote `scripts/pong_finish.py` to make the videos and plot from the checkpoints. It fixed a bug where its notebook runner overwrote the Pong training cell; it restored the notebook from Git and added a check that no cell's code changes on save. | The `train_cartpole` function and the Part 3 algorithm and settings were left unchanged; Claude Code diffed `train_lunarlander` against `train_cartpole` so that only the commented lines differ. Every notebook save was checked so that no cell code was modified. I checked the Pong run's log and the scores file, and kept checkpoints out of the repository. |
| Analysis & interpretation | Yes | Advice + Information. Claude Code described each video's behavior from extracted frames, computed the seed comparison numbers, counted failure transitions in the CartPole replay buffer to explain the collapse at episode 460, and found the step where Pong first beat random. Claude suggested the Lunar Lander starting settings and a stopping rule (stop if the first configuration's final 50-episode average exceeded 100). | Claude's review caught three weak claims, and I had them fixed: a vague "first beat random" range (replaced by a defined rule giving step 193,245), two different random-agent scores (−19.3 vs. −20.3, now explained), and an unsupported explanation of the CartPole collapse (replaced by one backed by the failure-transition counts). The first Lunar Lander configuration reached +255.1, so per the stopping rule no other configurations were tried, and the report says so. |
| Report writing, formatting, editing | Yes | Creation. Claude Code drafted the report from the notes files, CSVs, plots and work log, built the PDF and checked every page for layout problems. Claude drafted this statement from the record of what we did. | The report was restricted to logged results, with no invented observations or failed attempts. Claude's review added a sentence stating how Pong was trained, since the notebook's training cell has no output. I read the report and made changes to it before submitting it. |
