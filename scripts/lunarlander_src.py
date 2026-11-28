"""Source code of the Part 2 notebook cells (train_lunarlander and the run cell), generated from a config.

Used both to write the cells into notebooks/lab4.ipynb and to run extra tuning attempts outside the
notebook, so every attempt runs exactly the code that ends up in the notebook.
"""

# Attempt 1 settings (the starting point given for this lab)
BASE_CONFIG = dict(num_episodes=800, lr=5e-4, gamma=0.99, buffer_size=100_000, batch_size=64,
                   update_target_every=1000, epsilon_start=1.0, epsilon_min=0.01, epsilon_decay=0.995)

TEMPLATE = '''# train_cartpole, copied and adapted for Lunar Lander. Every change from train_cartpole is marked "CHANGED".
def train_lunarlander(seed=0,
                      num_episodes={num_episodes},        # CHANGED (600): harder task, needs more episodes to learn
                      lr={lr},                  # CHANGED (1e-3): smaller steps; the bigger, noisier rewards here make 1e-3 unstable
                      gamma={gamma},                # discount factor (same as CartPole)
                      buffer_size={buffer_size:_},       # CHANGED (10_000): episodes are up to 1000 steps, so 10k would hold only ~10-20
                                                 #   episodes; a bigger buffer keeps rare experiences like landings and crashes
                      batch_size={batch_size},              # CHANGED (32): bigger batches average out the noisier rewards
                      update_target_every={update_target_every},   # CHANGED (500): steadier targets for the longer, harder task
                      epsilon_start={epsilon_start},
                      epsilon_min={epsilon_min},           # CHANGED (0.1): landing needs precise control at the end, and 10% random
                                                 #   engine firing near the ground would keep causing crashes
                      epsilon_decay={epsilon_decay},       # CHANGED (0.99): explore for longer; with 0.99, epsilon would hit its floor
                                                 #   by episode ~230, before the agent has seen enough of this bigger task
                      video_prefix=None):        # e.g. "lunarlander" to save videos during training
    """Train a DQN on Lunar Lander. Returns the list of episode rewards."""
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    env = gym.make("LunarLander-v3", render_mode="rgb_array")   # CHANGED: the environment
    env.action_space.seed(seed)
    state_dim = env.observation_space.shape[0]   # 8 for Lunar Lander (4 for CartPole): the network input adapts automatically
    action_dim = env.action_space.n              # 4 for Lunar Lander (2 for CartPole): the network output adapts automatically

    model = DQN(state_dim, action_dim).to(device)
    target_model = DQN(state_dim, action_dim).to(device)   # a slowly updated copy, used for the targets
    target_model.load_state_dict(model.state_dict())
    optimizer = optim.Adam(model.parameters(), lr=lr)
    replay_buffer = deque(maxlen=buffer_size)              # memory of past transitions
    epsilon = epsilon_start

    def select_action(state, epsilon):
        """Epsilon-greedy: random action with probability epsilon, otherwise the action with the highest Q-value."""
        if random.random() < epsilon:
            return env.action_space.sample()
        with torch.no_grad():
            q_values = model(torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0))
        return torch.argmax(q_values).item()

    def train_step():
        """One gradient step on a random batch from the replay buffer."""
        if len(replay_buffer) < batch_size:
            return
        batch = random.sample(replay_buffer, batch_size)
        states, actions, rewards, next_states, dones = map(np.array, zip(*batch))

        states = torch.as_tensor(states, dtype=torch.float32, device=device)
        actions = torch.as_tensor(actions, dtype=torch.long, device=device)
        rewards = torch.as_tensor(rewards, dtype=torch.float32, device=device)
        next_states = torch.as_tensor(next_states, dtype=torch.float32, device=device)
        dones = torch.as_tensor(dones, dtype=torch.float32, device=device)

        # Q(s, a) for the actions that were actually taken
        q_values = model(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        # Q-learning target: r + gamma * max_a' Q_target(s', a'), with no future value at the end of an episode
        with torch.no_grad():
            next_q_values = target_model(next_states).max(1)[0]
            targets = rewards + gamma * next_q_values * (1 - dones)

        loss = nn.MSELoss()(q_values, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    def record_video(filename, max_steps=1000):   # CHANGED (500): Lunar Lander episodes can last up to 1000 steps
        """Play one episode greedily (no exploration) and save it as an mp4."""
        frames = []
        state, info = env.reset()
        for _ in range(max_steps):
            frames.append(env.render())
            state, _, terminated, truncated, _ = env.step(select_action(state, epsilon=0.0))
            if terminated or truncated:
                break
        imageio.mimsave(filename, frames, fps=30)

    # Training loop
    rewards_list = []
    total_steps = 0
    state, info = env.reset(seed=seed)
    for episode in range(num_episodes):
        if episode > 0:
            state, info = env.reset()
        total_reward = 0

        while True:
            action = select_action(state, epsilon)
            next_state, reward, terminated, truncated, info = env.step(action)
            # Only a real ending (crash or landing) means "no future reward". Hitting the time limit doesn't.
            replay_buffer.append((state, action, reward, next_state, terminated))
            train_step()
            total_steps += 1
            if total_steps % update_target_every == 0:
                target_model.load_state_dict(model.state_dict())
            state = next_state
            total_reward += reward
            if terminated or truncated:
                break

        rewards_list.append(total_reward)
        epsilon = max(epsilon_min, epsilon * epsilon_decay)

        if video_prefix and episode % 400 == 0:   # CHANGED (200): videos at episodes 0 and 400 (plus the final one)
            record_video(f"{{video_prefix}}_episode_{{episode}}.mp4")
        if episode % 100 == 0:
            print(f"  seed {{seed}}, episode {{episode}}: avg reward (last 50) = {{np.mean(rewards_list[-50:]):.1f}}")

    if video_prefix:
        record_video(f"{{video_prefix}}_final.mp4")
    return rewards_list'''

RUN_CELL = '''import time
import pandas as pd

t0 = time.time()
results_ll = {}
results_ll["Lunar Lander, seed 0"] = [train_lunarlander(seed=0, video_prefix="../videos/lunarlander")]
print(f"Training time: {(time.time() - t0) / 60:.1f} min")

fig = plt.figure(figsize=(9, 5))
plot_runs(results_ll, title="Lunar Lander DQN")
fig.savefig("../plots/lunarlander.png", dpi=150, bbox_inches="tight")

rewards_ll = results_ll["Lunar Lander, seed 0"][0]
pd.DataFrame({"episode": range(len(rewards_ll)), "reward": rewards_ll}).to_csv("../results/lunarlander_seed0.csv", index=False)
print(f"First 50 episodes: {np.mean(rewards_ll[:50]):.1f} | last 50 episodes: {np.mean(rewards_ll[-50:]):.1f}")'''


def make_source(config=None):
    cfg = dict(BASE_CONFIG, **(config or {}))
    return TEMPLATE.format(**cfg)
