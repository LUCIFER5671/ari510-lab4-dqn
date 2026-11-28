# CartPole (Part 1): notes

Run: `train_cartpole` from `notebooks/lab4.ipynb`, unchanged, with its default settings (600 episodes, lr 1e-3, buffer 10,000, batch 32, target network updated every 500 steps, epsilon 1.0 x 0.99 per episode down to 0.1). Seed 0 (with videos) and seed 1, both on the RTX 5060 (cuda).
Files: `plots/cartpole_seeds.png` (the notebook's `plot_runs`, 20-episode average), `results/cartpole_seed0.csv` / `cartpole_seed1.csv` (per-episode rewards), `videos/cartpole_episode_{0,200,400}.mp4` and `videos/cartpole_final.mp4` (seed 0, greedy).

Below, "50-episode average at episode N" means the average of episodes N-49 to N, the same as the notebook's "avg reward (last 50)" printout. Episodes are numbered from 0.

## What the agent does: start vs. end (seed 0 videos)

Videos are greedy (epsilon = 0) episodes recorded during training. I looked at frames from the episode-0 and final videos (every 3rd frame of episode 0, every 21st frame of the final).

| Video | Length (= reward) |
|---|---|
| `cartpole_episode_0.mp4` | 80 steps |
| `cartpole_episode_200.mp4` | 101 steps |
| `cartpole_episode_400.mp4` | 500 steps (the maximum) |
| `cartpole_final.mp4` | 500 steps (the maximum) |

- **Episode 0 (after one episode of training):** The pole starts nearly upright, leans to the **right**, and keeps leaning further right for the whole episode. The cart slowly creeps to the right underneath it, but never far enough or fast enough to bring the pole back up: there's no correction, just a steady drift in the same direction. After 80 steps the pole tips past the angle limit and the episode ends, with the cart still well inside the track (about a quarter of the way to the right edge). So it didn't fail by running off the track; the pole fell. (80 steps is already longer than a typical random episode, around 20 steps, but it isn't balancing anything.)
- **Final (after 600 episodes):** The pole stays almost perfectly vertical for the full 500 steps, so the episode ends on the time limit, not a failure. The visible motion is just tiny wobbles of the pole left and right of vertical, which the cart corrects immediately with small pushes. Early on the cart drifts a short way left of center, then stays in roughly the same spot for the rest of the episode instead of wandering toward an edge.
- **What changed:** It went from pushing in a way that lets the pole fall to one side, to making constant small corrections that keep the pole balanced, and it also learned to keep the cart from drifting. Its greedy policy at the end of training hits the 500-step cap. The training episodes around the same time don't always reach 500, because training still takes 10% random actions (epsilon floor 0.1).

## How different are the two seeds?

| | Seed 0 | Seed 1 |
|---|---|---|
| First episode with a 50-episode average of 200+ | **episode 376** (200.4) | **episode 160** (202.3) |
| Best 50-episode average | 446.9 (episode 462) | 386.5 (episode 376) |
| Final 50-episode average (episodes 550-599) | **386.3** | **231.5** |
| Episodes reaching 500 | 85 (first at episode 368) | 111 (first at episode 183) |

50-episode average every 50 episodes:

| Episode | 99 | 149 | 199 | 249 | 299 | 349 | 399 | 449 | 499 | 549 | 599 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Seed 0 | 61 | 173 | 147 | 144 | 126 | 154 | 249 | 437 | 241 | 166 | 386 |
| Seed 1 | 31 | 164 | 227 | 217 | 216 | 283 | 348 | 361 | 233 | 200 | 232 |

- **Very different, from settings that are identical except for the seed.** Seed 1 reached a 200+ average **216 episodes earlier** than seed 0 (episode 160 vs 376). Seed 0 spent episodes ~120-370 stuck on a plateau around 100-190, while seed 1 kept climbing.
- **Which seed is "better" depends on when you stop.** Seed 1 was ahead for most of training (for example 283 vs 154 at episode 349). Seed 0 had the higher peak (446.9 vs 386.5) and the higher final average (386.3 vs 231.5). Only because seed 1 happened to be in a dip at episode 599 does it end 155 points lower.
- **Both runs have the same overall shape:** nothing for about 80-100 episodes, a fast rise, then large swings instead of a steady climb to 500. Neither run "solved" CartPole and stayed solved.
- **Takeaway:** One run of a setting tells you very little. Depending on which seed and which stopping point you happened to pick, you could conclude either "this setting learns CartPole by episode 160" or "it needs 376 episodes", and the final score could differ by 155 points. Comparing two settings (or two algorithms) fairly needs several seeds per setting, and a comparison over the whole curve (or an average over the last stretch of episodes), not one number at one episode.

## A drop after rising

**Seed 0, episodes ~455-550 (the clearest one).**

- **Before:** 23 of the 25 episodes from 435 to 459 are perfect 500s (the 20-episode average reaches **492.9 at episode 454**, and the 50-episode average peaks at **446.9 at episode 462**).
- **The collapse starts at episode 460:** rewards go 500, 500, 500 then **159, 109, 143, 74, 33, 148, 11, 26, 75, 158**. Over the next ~90 episodes most episodes last only 100-200 steps.
- **Bottom:** The 20-episode average falls to **132.4 at episode 549**, and the 50-episode average falls from 437 at episode 449 to **166 at episode 549**.
- **Recovery:** It climbs back quickly to a 20-episode average of **436.1 by episode 571**.

Seed 1 shows the same pattern: its 20-episode average drops from **378.8 at episode 450 to 94.7 at episode 543**, then recovers to **390.2 by episode 593**. Both runs collapse at nearly the same point in training.

**Possible explanation (for the report's question 3).** By episode ~450 the agent is surviving 500 steps an episode, so the 10,000-transition replay buffer holds only about the last 20 episodes, and nearly all of it is "pole upright, everything fine" states. There are almost no examples of the pole falling left in it, so the network stops being trained on what to do when things go wrong, and its Q-values for those states drift (it "forgets" them). The target network is copied from the online network every 500 steps (about once per episode at this stage), so any error in the online network quickly becomes the target it trains toward, which can amplify it. Then a few unlucky states (helped by the 10% random actions) lead to failures the network no longer knows how to handle, and it collapses. The failures themselves then refill the buffer with "falling" examples, which is why it recovers within ~20-50 episodes. This is a known issue with DQN on CartPole with a small buffer and a fixed learning rate, sometimes called catastrophic forgetting.
