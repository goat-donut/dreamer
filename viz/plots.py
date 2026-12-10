"""
Графики для отчёта.
"""
import argparse
import json
import os

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.eval import load_agent
from env.race_env import RaceEnv


@torch.no_grad()
def agent_rollout(agent, env, length):
    """Кадры и действия агента на отрезке длиной length без вылета"""
    while True:
        obs, _ = env.reset()
        agent.reset()
        frames, actions = [obs], [0]
        for t in range(length - 1):
            a = agent.act(obs, t == 0)
            obs, _, term, _, _ = env.step(a)
            frames.append(obs)
            actions.append(a)
            if term:
                break
        if len(frames) == length:
            return np.stack(frames), np.array(actions)


@torch.no_grad()
def horizon_error(agent, n=24, context=10, horizon=60, seed=0):
    """MSE между воображением и реальностью на каждом шаге после context.
    Для сравнения: модель, которая просто повторяет последний увиденный кадр"""
    env = RaceEnv(twist=(0.5, 2.0), seed=seed)
    data = [agent_rollout(agent, env, context + horizon) for _ in range(n)]
    obs = torch.as_tensor(np.stack([d[0] for d in data]))
    act = torch.as_tensor(np.stack([d[1] for d in data]))
    is_first = torch.zeros(act.shape, dtype=torch.bool)
    is_first[:, 0] = True

    dream = agent.wm.open_loop(obs, act, is_first, context)[:, context:].float() / 255
    real = obs[:, context:].float() / 255
    last = obs[:, context - 1:context].float() / 255
    mse = lambda a, b: ((a - b) ** 2).mean((0, 2, 3, 4)).numpy()
    return mse(dream, real), mse(last, real)


def plot_horizon(model, copy, path):
    h = np.arange(1, len(model) + 1)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(h, model, label="модель мира (воображение)", lw=2.5)
    ax.plot(h, copy, label="повтор последнего кадра", lw=2, ls="--", color="gray")
    ax.axvline(15, color="tab:red", lw=1, ls=":")
    ax.text(15.5, ax.get_ylim()[1] * 0.92, "горизонт обучения актёра (15)", color="tab:red", fontsize=9)
    ax.set_xlabel("шагов воображения без реальных кадров")
    ax.set_ylabel("MSE пикселей")
    ax.set_title("Насколько сон расходится с реальностью")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def smooth(x, k=15):
    """Скользящее среднее"""
    x = np.asarray(x, dtype=float)
    c = np.concatenate([[0], np.cumsum(x)])
    i = np.arange(len(x))
    lo, hi = np.maximum(i - k // 2, 0), np.minimum(i + k // 2 + 1, len(x))
    return (c[hi] - c[lo]) / (hi - lo)


def plot_training(log_path, path, switch=120_139):
    with open(log_path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    ep = [r for r in rows if r["type"] == "episode"]
    tr = [r for r in rows if r["type"] == "train"]
    step = np.array([r["step"] for r in ep]) / 1000
    ret = np.array([r["return"] for r in ep])
    crash = np.array([r["crashed"] for r in ep], dtype=float)
    tw = np.array([r.get("twist", 1.0) for r in ep])

    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
    sc = a1.scatter(step, ret, c=tw, cmap="viridis", s=12, vmin=0.5, vmax=2.0)
    a1.plot(step, smooth(ret), color="black", lw=2, label="среднее")
    cax = a1.inset_axes([0.62, 0.3, 0.3, 0.05])  # шкала внутри графика, чтобы оси X совпадали
    fig.colorbar(sc, cax=cax, orientation="horizontal", label="twist")
    a1.set_ylabel("награда за эпизод")
    a1.legend(loc="lower right")

    a2.plot(step, 100 * smooth(crash), color="tab:red", lw=2)
    a2.set_ylabel("вылеты, % (скольз. среднее)")

    ts = np.array([r["step"] for r in tr]) / 1000
    a3.plot(ts, smooth([r["recon"] for r in tr], 31), label="реконструкция кадра")
    a3.set_yscale("log")
    a3.set_ylabel("лосс реконструкции")
    a3b = a3.twinx()
    a3b.plot(ts, smooth([r["kl"] for r in tr], 31), color="tab:orange", label="KL")
    a3b.set_ylabel("KL", color="tab:orange")
    a3.set_xlabel("шагов в среде, тыс.")

    for ax in (a1, a2, a3):
        ax.axvline(switch / 1000, color="gray", ls="--", lw=1)
        ax.grid(alpha=0.3)
    a1.text(switch / 1000 + 2, 105, "случайный\ntwist 0.5–2.0", color="gray")
    a1.set_title("Обучение DreamerV3 на мини-гонке")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpt", nargs="?")
    p.add_argument("--log", default=None, help="log.jsonl для кривой обучения")
    p.add_argument("--out", default="media")
    args = p.parse_args()
    torch.manual_seed(0)

    if args.log:
        plot_training(args.log, os.path.join(args.out, "training.png"))
        print("training.png")
    if not args.ckpt:
        return

    agent, _ = load_agent(args.ckpt, "cpu")
    agent.wm.eval()
    model, copy = horizon_error(agent)
    plot_horizon(model, copy, os.path.join(args.out, "horizon.png"))
    print("horizon.png:", " ".join(f"{k}:{model[k - 1]:.4f}" for k in (1, 5, 15, 30, 60)))


if __name__ == "__main__":
    main()
