"""
Оценка агента и базовых стратегий на новых трассах разной извилистости
"""
import argparse

import numpy as np
import torch

from agent.agent import Agent
from agent.behavior import Behavior
from agent.world_model import WorldModel
from env.autopilot import autopilot
from env.race_env import RaceEnv


def load_agent(path, device):
    ckpt = torch.load(path, map_location=device)
    wm = WorldModel(n_actions=5).to(device)
    behavior = Behavior(wm.rssm.feat_dim, 5).to(device)
    wm.load_state_dict(ckpt["wm"])
    behavior.load_state_dict(ckpt["behavior"])
    return Agent(wm, behavior, device), ckpt["step"]


class RandomPolicy:
    """Нижняя граница: случайное действие на каждом шаге"""
    def __init__(self, env, seed=0):
        self.rng, self.n = np.random.default_rng(seed), env.n_actions

    def reset(self):
        pass

    def act(self, obs, is_first, greedy=False):
        return int(self.rng.integers(self.n))


class AutopilotPolicy:
    """Автопилот на правилах. Видит саму трассу, а не кадр, так что это нечестное преимущество"""
    def __init__(self, env, speed=1.3):
        self.env, self.speed = env, speed

    def reset(self):
        pass

    def act(self, obs, is_first, greedy=False):
        return autopilot(self.env, target_speed=self.speed)


def evaluate(make_policy, twist, episodes, seed=123, greedy=False):
    env = RaceEnv(twist=twist, seed=seed)
    policy = make_policy(env)
    returns, crashes, laps = [], [], []
    for _ in range(episodes):
        obs, _ = env.reset()
        policy.reset()
        is_first, total, done = True, 0.0, False
        while not done:
            a = policy.act(obs, is_first, greedy)
            is_first = False
            obs, r, term, trunc, info = env.step(a)
            total += r
            done = term or trunc
        returns.append(total)
        crashes.append(term)
        laps.append(info["laps"])
    return np.mean(returns), np.mean(crashes), np.mean(laps)


def report(name, make_policy, args):
    print(f"\n{name}")
    print(f"{'twist':>6} {'награда':>8} {'вылеты':>7} {'круги':>6}")
    for twist in args.twists:
        ret, crash, laps = evaluate(make_policy, twist, args.episodes, greedy=args.greedy)
        print(f"{twist:6.2f} {ret:8.1f} {crash:7.0%} {laps:6.2f}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpts", nargs="*")
    p.add_argument("--twists", type=float, nargs="+", default=[0.5, 1.0, 1.5, 2.0])
    p.add_argument("--episodes", type=int, default=8)
    p.add_argument("--greedy", action="store_true", help="самое вероятное действие вместо сэмпла")
    p.add_argument("--baselines", action="store_true", help="ещё случайная стратегия и автопилот")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    if args.baselines:
        report("случайные действия", RandomPolicy, args)
        for speed in (1.3, 1.7, 2.0):
            report(f"автопилот, скорость {speed}", lambda env: AutopilotPolicy(env, speed), args)
    for path in args.ckpts:
        agent, step = load_agent(path, device)
        report(f"{path} (шаг {step})", lambda env: agent, args)


if __name__ == "__main__":
    main()
