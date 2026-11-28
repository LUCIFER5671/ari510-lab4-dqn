# Lunar Lander (Part 2): notes

Run: `train_lunarlander` in `notebooks/lab4.ipynb` (a copy of `train_cartpole` with the changes listed below), `LunarLander-v3`, seed 0, 800 episodes, on the RTX 5060 (cuda). Training took **18.5 minutes**.
Files: `plots/lunarlander.png` (the notebook's `plot_runs`, 20-episode average), `results/lunarlander_seed0.csv` (per-episode rewards), `results/lunarlander_runs.csv` (attempt log), `videos/lunarlander_episode_0.mp4`, `_400.mp4` and `_final.mp4` (greedy, epsilon = 0).

## Result

| | 50-episode average |
|---|---|
| Start (episodes 0-49) | **-154.7** |
| Final (episodes 750-799) | **+255.1** |
| Best (ending at episode 552) | +265.2 |

- **It learned to land.** The final 50-episode average is 410 points higher than the start, and above the 200 that counts as solving the task.
- **Milestones (first episode where the 50-episode average reaches...):** -100 at episode 92, **0 at episode 214**, 100 at episode 324, **200 at episode 410**.
- **Last 50 episodes:** 48 scored 200 or more, one scored 100-200, and **one crashed (-326)**.
- **No collapse like CartPole's.** After passing 200, the curve wobbles but doesn't fall apart. The lowest 20-episode average after episode 450 was 178.0 (episode 715), and it recovered to about 265 by the end.

## What the final agent does (`videos/lunarlander_final.mp4`)

I extracted every 8th frame of the 255-frame video. One video frame is one environment step.

1. **Steps 0-40:** The lander starts at the top center and begins to fall, already pushed slightly to the right (each episode starts with a random push).
2. **Steps 40-120:** It fires the main engine in short bursts (flame particles below it) to slow the fall, while drifting right. It doesn't fully cancel the sideways drift, so it ends up descending over the **right flag** rather than the center of the pad.
3. **Steps ~130-150: touchdown.** It **lands on the pad just inside the right flag**, upright except for a slight tilt, with both legs down. It doesn't bounce and doesn't crash.
4. **Steps ~150-190:** It shuffles a little to the left with small side-engine puffs and settles on the pad, on the right half between the flags.
5. **Steps ~190-255:** It sits still on the pad. The episode ends at step 255, when the lander comes to rest (the environment ends the episode once the lander stops moving).

**Verdict: it lands, gently and between the flags, in about 150 steps.** It doesn't hover (no wasted time above the pad) and doesn't crash. Its one weakness in this video is the sideways drift at the start, which it corrects late, so it touches down near the edge of the pad instead of in the middle.

**For comparison, episode 0 (`lunarlander_episode_0.mp4`, 66 steps):** no engine flames at all. The untrained agent lets the lander free-fall with a slight tilt and drift to the left, and it hits the ground hard next to the left flag after 66 steps. That's a crash. The episode-400 video (208 steps) is in between: training at that point averaged 190.

## What changed from CartPole, and why

The network (`DQN`, two hidden layers of 128) and the algorithm (epsilon-greedy, replay buffer, target network, Q-learning target, MSE loss, Adam) are unchanged. The network's input and output sizes adapt on their own, because `state_dim` and `action_dim` are read from the environment (8 inputs and 4 actions here, vs 4 and 2 for CartPole). Every change is marked `CHANGED` with a comment in the notebook:

| Setting | CartPole | Lunar Lander | Why |
|---|---|---|---|
| Environment | `CartPole-v1` | `LunarLander-v3` | The task |
| `num_episodes` | 600 | 800 | Harder task; it took ~410 episodes just to reach a 200 average |
| `buffer_size` | 10,000 | 100,000 | Episodes can be up to 1000 steps, so 10k would hold only ~10-20 episodes. A bigger buffer keeps rare experiences (landings, crashes) around longer, which is exactly what CartPole's small buffer lost before its collapse |
| `batch_size` | 32 | 64 | Rewards are much noisier (shaping rewards every step, plus -100 / +100 at the end); bigger batches average that out |
| `lr` | 1e-3 | 5e-4 | Smaller, steadier updates with the larger, noisier reward scale |
| `update_target_every` | 500 | 1000 | Steadier targets for a longer, harder task |
| `epsilon_decay` | 0.99 | 0.995 | Explore for longer. With 0.99, epsilon reaches its floor by episode ~230; with 0.995 it was still 0.135 at episode 400 and 0.018 at the end |
| `epsilon_min` | 0.1 | 0.01 | Landing needs precise control at the very end. 10% random engine firing near the ground would keep knocking it over |
| Videos | episodes 0, 200, 400, final; max 500 steps | episodes 0, 400, final; max 1000 steps | Lunar Lander episodes can last up to 1000 steps |
| `gamma` | 0.99 | 0.99 (unchanged) | |

## What didn't work / other attempts

- **Only one configuration was needed.** The plan allowed up to 3 attempts, stopping early if the first one reached a final 50-episode average above 100. Attempt 1 (the starting configuration above) reached +255.1, so no other configurations were tried. It's logged in `results/lunarlander_runs.csv`, and its curve is `plots/lunarlander_attempt1.png`.
- **So there is no failed configuration to report from this run.** The weak spots are all within the successful run:
  - **Slow early progress:** the average was still negative until episode 214, while epsilon was high and the agent mostly crashed or drifted.
  - **Dips after solving:** there was a dip around episodes 690-720 (20-episode average down to 178).
  - **Occasional crashes even at the end:** one episode in the last 50 scored -326.
  - **Drift correction:** the final video still shows late correction of sideways drift.
- **Caveat:** This is a single seed. CartPole showed how much two seeds of the same setting can differ (216 episodes apart in when they first reached a 200 average), so this config might not do as well on another seed.
