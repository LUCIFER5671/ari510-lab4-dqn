"""Sanity-check the environment: CUDA GPU + the three lab environments."""
import torch
import gymnasium as gym
import ale_py

gym.register_envs(ale_py)

print("torch", torch.__version__, "| CUDA build", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    x = torch.randn(1024, 1024, device="cuda")
    print("GPU matmul ok:", float((x @ x).sum()) == float((x @ x).sum()))

for name in ["CartPole-v1", "LunarLander-v3", "PongNoFrameskip-v4"]:
    env = gym.make(name)
    obs, info = env.reset(seed=0)
    obs, r, term, trunc, info = env.step(env.action_space.sample())
    print(f"{name}: OK  obs shape={getattr(obs, 'shape', None)}  actions={env.action_space}")
    env.close()
