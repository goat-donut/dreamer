"""
Что модель видит в воображении: слева реальность, справа модель
"""
import sys

import numpy as np
import torch
from PIL import Image

from env.autopilot import NoisyAutopilot
from env.race_env import RaceEnv
from agent.world_model import WorldModel


def rollout(env, policy, length):
    """Эпизод длиной length без вылета"""
    while True:
        obs, _ = env.reset()
        policy.reset()
        frames, actions = [obs], [0]
        for _ in range(length - 1):
            a = policy(env)
            obs, _, term, _, _ = env.step(a)
            frames.append(obs)
            actions.append(a)
            if term:
                break
        if len(frames) == length:
            return np.stack(frames), np.array(actions)


def dream_gif(wm, path, device, n=3, context=10, horizon=60, seed=0, scale=4):
    env = RaceEnv(seed=seed)
    policy = NoisyAutopilot(np.random.default_rng(seed))
    T = context + horizon
    data = [rollout(env, policy, T) for _ in range(n)]
    obs = torch.as_tensor(np.stack([d[0] for d in data]), device=device)
    act = torch.as_tensor(np.stack([d[1] for d in data]), device=device)
    is_first = torch.zeros(n, T, dtype=torch.bool, device=device)
    is_first[:, 0] = True

    wm.eval()
    dream = wm.open_loop(obs, act, is_first, context).cpu().numpy()
    wm.train()
    real = obs.cpu().numpy()

    frames = []
    for t in range(T):
        bar = np.zeros((3, 64 * 2 + 2, 3), dtype=np.uint8)
        bar[:] = (40, 200, 40) if t < context else (220, 40, 40)
        rows = []
        for i in range(n):
            gap = np.full((64, 2, 3), 255, dtype=np.uint8)
            rows += [np.concatenate([real[i, t], gap, dream[i, t]], 1), bar]
        img = np.concatenate(rows, 0)
        frames.append(Image.fromarray(img.repeat(scale, 0).repeat(scale, 1)))
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=60, loop=0)


if __name__ == "__main__":
    ckpt = sys.argv[1] if len(sys.argv) > 1 else "runs/kaggle2/ckpt.pt"
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    wm = WorldModel(n_actions=5).to(device)
    wm.load_state_dict(torch.load(ckpt, map_location=device)["wm"])
    dream_gif(wm, "media/dream.gif", device)
    print("saved media/dream.gif")
