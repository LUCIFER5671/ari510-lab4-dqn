# Pong (Part 3): checkpoint videos and learning-curve notes

Run: `PongNoFrameskip-v4`, notebook DQN settings, 2,000,000 agent steps (2.08 h on an RTX 5060 Laptop GPU).
The agent is the **green paddle on the right**. The opponent is the built-in computer player (orange, left).

Videos: one full greedy game per checkpoint (epsilon = 0), all with the same reset seed (7), recorded with the notebook's `record_atari_video` logic (`scripts/pong_finish.py`). Each video frame is one agent step (4 game frames) played at 30 fps, so the videos run about 2x real speed. These notes come from frame strips extracted with ffmpeg (1 frame/second for an overview, plus every 2nd-5th frame through individual points) and from tracking the paddle and ball positions in each frame.

| Video | Checkpoint | Score | Points won / lost | Length |
|---|---|---|---|---|
| `videos/pong_200k.mp4` | 200,000 steps | **-19** | 2 / 21 | 1,303 frames (43 s) |
| `videos/pong_500k.mp4` | 500,000 steps | **-15** | 6 / 21 | 3,026 frames (101 s) |
| `videos/pong_1M.mp4` | 1,000,000 steps | **-7** | 14 / 21 | 5,951 frames (198 s) |
| `videos/pong_final.mp4` | 2,000,000 steps (`final.pt`) | **+21** | 21 / 0 | 1,991 frames (66 s) |

Point sequences (W = agent scores, L = opponent scores):

```
200k   LLLLLWLLLLLLLWLLLLLLLLL
500k   LWLWLLLLLLLLLLWLLWLWLLLLWLL
1M     WLLWLWLWLWWWLLWLLWLWLLLLLWLWLLWLLWL
final  WWWWWWWWWWWWWWWWWWWWW
```

## 200k steps: score -19

- **What the paddle does:** It moves almost constantly (it changes position in 85% of frames), but mostly in big sweeps from one wall to the other instead of following the ball. It spends a lot of time pinned against the bottom wall: its median height is near the bottom of the court, and it sits against a wall in about 37% of frames. When the ball comes toward it, the paddle lines up with the ball's height only 17% of the time.
- **Points:** Most points end in about 35 frames, the fastest a point can go. The opponent returns the serve and the ball goes straight past the paddle. In the clearest miss, the paddle was moving in the right direction and reached the ball's height, but kept going and let it slip by.
- **What it gets right:** It did return the ball a couple of times. Both points it won came from a sweep that happened to cross the ball's path, after which the opponent missed. These look more like lucky intercepts than aimed shots: right after the hit, the paddle swings back to the bottom wall.
- **Still struggles with:** Basically everything. It doesn't follow the ball, and it treats the walls as resting places.

## 500k steps: score -15

- **What the paddle does:** The paddle now visibly moves toward the ball as it approaches and is often at the right height when the ball arrives. It returned the ball several times in one point (two clean returns in the point won at frames 338-463). It spends less time against the walls (21% of frames vs 37%), and its position is spread across the whole height of the court instead of sitting at the bottom.
- **Changed from 200k:** Points last much longer (median 95 frames vs 35), because the agent now returns the ball instead of letting the first shot through. It won 6 points instead of 2, and most of those came from rallies the opponent eventually lost.
- **Still struggles with:** Timing and fine positioning. It often heads toward the ball but arrives a little late or slightly off, especially on steep shots near the bottom of the court. Between shots it drifts away instead of returning to the middle, so a sharp-angled return from the opponent catches it out of position. It still lost 21 points.

## 1M steps: score -7

- **What the paddle does:** It's a real rally player now. The opponent returned the ball 31 times in this game and the agent about 25 times. One point lasted 644 frames (about 21 seconds of video) with the ball crossing the court many times before the agent won it. It's lined up with the ball's height on approach about twice as often as at 500k (26% vs 13%).
- **Changed from 500k:** It returns the ball consistently enough to trade shots, instead of getting lucky once per point. It won 14 points, and the game is close for long stretches (from 5-4 down it took several points in a row).
- **Still struggles with:** It still loses more points than it wins. Between returns it still swings out to the top or bottom wall, and it loses points to fast, steep balls when it's on the wrong side of the court. It wins points mostly by outlasting the opponent in rallies, not with a deliberate shot.

## Final (2M steps): score +21, a perfect game

- **What the paddle does:** Every point follows the same routine, which is why every point takes almost the same time (91-95 frames each):
  1. After each point the paddle drops down and parks against the **bottom wall** while the serve goes to the opponent.
  2. The opponent returns the serve on a downward diagonal toward the bottom-right.
  3. The paddle comes up off the wall to meet it, and hits the ball with the **top edge** of the paddle, not the middle.
  4. Hitting it with the edge sends the ball back fast and at a steep angle. It bounces off the top wall and comes down past the opponent's paddle, which can't move fast enough to get there. The opponent misses.
- **Changed from 1M:** Instead of long back-and-forth rallies, it found one shot that wins outright, and it plays the same shot every time. It never needs more than one return per point.
- **Still struggles with:** It never lost a point in this game, but its play is narrow. It's very good at this one serve-and-return sequence and does little else; it parks at the wall instead of covering the court. If the opponent hit the ball somewhere unusual, it might be in trouble. That this policy is so specialized also suggests it's exploiting a predictable pattern in the built-in opponent more than playing general Pong. It didn't score 21-0 every game: the training curve over the last 250k steps averages +17.9, with occasional games in the low teens.

## When did it first do better than random?

The random agent averages **-19.3** (3 games: -19, -21, -18).

The notebook's own random-agent cell (`notebooks/pong_local.ipynb`, section 3.4) reran 3 unseeded random games when its outputs were saved and got -20.3, so the random line on the notebook's curve differs from the -19.3 measured at the start of the training run (`results/pong/random_score.txt`). This report uses -19.3.

- **0-150k steps (exploration still decaying):** The agent was actually slightly **worse** than random (average -20.5 over 161 games, with no game better than -15). Early greedy actions tended to park the paddle against a wall, which loses faster than random wiggling.
- **First beat random at step 193,245 (game #191).** This is the first step where the 20-game rolling average rises above the random score (-19.3) and stays above it for at least the next 20 games. (It's also the first time it crosses at all.) The average had been at -19.8 to -19.9 a few games earlier and kept climbing afterwards (-19.0 by game #193, above -18 for good from about 237k steps). Epsilon had already reached its floor of 0.01 at 150k steps, so this is the greedy policy itself getting better, not less random play. The 200k-250k block averages -17.8 vs -20.5 for the first 150k steps, and games with -15 or better start to appear.
- **What the paddle was doing then:** The 200k checkpoint, only ~7k steps later, is the closest look. The paddle still mostly sweeps between the walls and often parks at the bottom, but it now intercepts some of the opponent's returns and wins the occasional point (2 points in the video, both after a sweep crossed the ball's path and the opponent then missed). A random agent almost never hits the ball. The first real skill wasn't following the ball; it was getting into the ball's path *sometimes*, and doing it often enough to lose a bit more slowly than random.
- **Later milestones:** Clearly better from about 445k steps (20-game average above -15 and holding; the 500k video shows actual ball tracking). It won its first game at about 1.01M steps (its first game scoring 0 or better), and the 20-game average turned positive at about 1.21M steps. The biggest jump was between 1M and 1.3M steps, from about -10 to about +15, when the 1M rally play turned into the final's one-shot winner. The first 21-0 game came at 1.31M steps.

## Training scores by 250k-step block

| Training steps | Games | Avg score | Best game |
|---|---|---|---|
| 0-250k | 218 | -20.0 | -11 |
| 250k-500k | 77 | -15.4 | -8 |
| 500k-750k | 56 | -13.8 | -2 |
| 750k-1M | 49 | -10.5 | -2 |
| 1M-1.25M | 49 | -1.3 | +19 |
| 1.25M-1.5M | 85 | +14.0 | +21 |
| 1.5M-1.75M | 96 | +16.5 | +21 |
| 1.75M-2M | 100 | +17.9 | +21 |

These are the training games, played with epsilon = 0.01 (1% random actions). The videos above are fully greedy, which is part of why the final video is a perfect game while the training average is +17.9. The number of games per block falls and then rises again because game length changes: early games are short losses, mid-training games are long rallies, and late games are quick wins.

- **Final 20-game average: +17.95** vs **-19.3** for the random agent (37.3 points better).
- **21-0 games during training: 22** (the first at step ~1.31M), plus the perfect game in the final video.

Curve: `plots/pong.png`.
