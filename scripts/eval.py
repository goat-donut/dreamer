"""
Оценка агента на новых трассах разной извилистости.
"""
import argparse
import json

import numpy as np
import torch

from agent.agent import Agent
from agent.behavior import Behavior
from agent.world_model import WorldModel
from env.race_env import RaceEnv


def load_agent(path, device):
    ckpt = torch.load(path, map_location=device)
    wm = WorldModel(n_actions=5).to(device)
    behavior = Behavior(wm.rssm.feat_dim, 5).to(device)
    wm.load_state_dict(ckpt["wm"])
    behavior.load_state_dict(ckpt["behavior"])
    return Agent(wm, behavior, device), ckpt["step"]


def evaluate(agent, twist, episodes, seed=123, greedy=False):
    env = RaceEnv(twist=twist, seed=seed)
    returns, crashes, laps = [], [], []
    for _ in range(episodes):
        obs, _ = env.reset()
        agent.reset()
        is_first, total, done = True, 0.0, False
        while not done:
            a = agent.act(obs, is_first, greedy)
            is_first = False
            obs, r, term, trunc, info = env.step(a)
            total += r
            done = term or trunc
        returns.append(total)
        crashes.append(term)
        laps.append(info["laps"])
    return np.mean(returns), np.mean(crashes), np.mean(laps)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpts", nargs="+")
    p.add_argument("--twists", type=float, nargs="+", default=[0.5, 1.0, 1.5, 2.0])
    p.add_argument("--episodes", type=int, default=8)
    p.add_argument("--greedy", action="store_true", help="самое вероятное действие вместо сэмпла")
    p.add_argument("--json", default=None, help="куда сохранить результаты")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    results = []
    for path in args.ckpts:
        agent, step = load_agent(path, device)
        print(f"\n{path} (шаг {step})")
        print(f"{'twist':>6} {'награда':>8} {'вылеты':>7} {'круги':>6}")
        for twist in args.twists:
            ret, crash, laps = evaluate(agent, twist, args.episodes, greedy=args.greedy)
            print(f"{twist:6.2f} {ret:8.1f} {crash:7.0%} {laps:6.2f}", flush=True)
            results.append({"ckpt": path, "step": step, "twist": twist,
                            "return": float(ret), "crash": float(crash), "laps": float(laps)})
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
