"""
Разбор вылетов агента: в каком повороте, на какой скорости и видела ли их модель мира заранее
"""
import argparse
from collections import deque

import numpy as np
import torch
from PIL import Image, ImageDraw

from env.race_env import SPACING, RaceEnv
from scripts.eval import load_agent
from viz.showcase import BG, FONT, WHITE, panel

AHEAD = 15        # сколько точек трассы (по 2 единицы) смотреть вперёд
SHARP = 15.0      # поворот круче этого радиуса считаем крутым


def radii(track):
    """Радиус поворота в каждой точке трассы"""
    d = np.roll(track, -1, 0) - track
    ang = np.arctan2(d[:, 1], d[:, 0])
    turn = np.abs((np.roll(ang, -1) - ang + np.pi) % (2 * np.pi) - np.pi)
    return SPACING / np.maximum(turn, 1e-9)


def crash_side(track, pos):
    """С какой стороны поворота вылетели: inner (срезал) или outer (вынесло наружу)"""
    n = len(track)
    j = int(np.argmin(np.linalg.norm(track - pos, axis=1)))
    t0 = track[(j + 1) % n] - track[j]
    t1 = track[(j + 6) % n] - track[(j + 5) % n]
    turn = t0[0] * t1[1] - t0[1] * t1[0]              # > 0 поворот налево
    side = t0[0] * (pos - track[j])[1] - t0[1] * (pos - track[j])[0]  # > 0 машина левее центра
    return "inner" if turn * side > 0 else "outer"


@torch.no_grad()
def crash_risk(agent, state, n=16):
    """Вероятность вылета за 15 воображаемых шагов по голове продолжения модели мира,
    среднее по n снам"""
    feats, _ = agent.behavior.imagine(agent.wm, {k: v.repeat(n, 1) for k, v in state.items()})
    alive = torch.sigmoid(agent.wm.cont(feats[1:]).squeeze(-1)).prod(0)
    return 1 - alive.mean().item()


def run(agent, twist, episodes, seed=123, keep=16, risk_every=25):
    env = RaceEnv(twist=twist, seed=seed)
    crashes, sharp_speed, normal_risk, brake_share = [], [], [], []
    for ep in range(episodes):
        obs, _ = env.reset()
        agent.reset()
        rad = radii(env.track)
        hist = deque(maxlen=keep)
        done, t = False, 0
        while not done:
            a = agent.act(obs, t == 0)
            ahead = rad[(env.idx + np.arange(AHEAD)) % len(rad)].min()
            state = {k: agent.state[k] for k in ("deter", "stoch")}
            hist.append(dict(obs=obs, speed=env.speed, ahead=ahead, action=a, state=state))
            if ahead < SHARP:
                sharp_speed.append(env.speed)
                brake_share.append(a == 2)
            if t % risk_every == 0:
                normal_risk.append(crash_risk(agent, state))
            obs, _, term, trunc, _ = env.step(a)
            done, t = term or trunc, t + 1
        if term:
            crashes.append(dict(
                twist=twist, episode=ep, step=t,
                speed=hist[-1]["speed"],
                ahead=min(h["ahead"] for h in hist),
                track_min=rad.min(),
                side=crash_side(env.track, env.pos),
                brakes=sum(h["action"] == 2 for h in hist),
                risk=[crash_risk(agent, h["state"]) for h in hist],
                frames=[h["obs"] for h in hist] + [obs],
                overview=env.renderer.overview(env.pos, 128)))
    return crashes, sharp_speed, normal_risk, brake_share


def crash_sheet(crashes, path, n=6, shown=(-15, -10, -5, -2, 0)):
    """Строка на вылет: трасса сверху и кадры перед вылетом с подписью риска"""
    P, rows = 128, crashes[:n]
    canvas = Image.new("RGB", ((len(shown) + 1) * (P + 8) + 8, len(rows) * (P + 30) + 8), BG)
    for i, c in enumerate(rows):
        y = 8 + i * (P + 30)
        panel(canvas, c["overview"], (8, y), P, f"twist {c['twist']}")
        for j, k in enumerate(shown):
            frame = c["frames"][len(c["frames"]) - 1 + k]
            label = "crash" if k == 0 else f"t{k}"
            panel(canvas, frame, (8 + (j + 1) * (P + 8), y), P, label)
            if k < 0:
                ImageDraw.Draw(canvas).text((8 + (j + 1) * (P + 8), y + P + 4),
                                            f"risk {c['risk'][k]:.0%}", WHITE, font=FONT)
    canvas.save(path)
    print(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpt", nargs="?", default="runs/kaggle2/ckpt.pt")
    p.add_argument("--twists", type=float, nargs="+", default=[1.75, 2.0])
    p.add_argument("--episodes", type=int, default=64)
    p.add_argument("--out", default="media/crashes.png")
    args = p.parse_args()
    torch.manual_seed(0)
    agent, _ = load_agent(args.ckpt, "cpu")

    allc, speeds, risks, brakes = [], [], [], []
    for twist in args.twists:
        c, s, r, b = run(agent, twist, args.episodes)
        allc += c; speeds += s; risks += r; brakes += b
        print(f"twist {twist}: вылетов {len(c)} из {args.episodes} ({len(c) / args.episodes:.0%})", flush=True)

    print("\nвылет  эпизод  шаг  скорость  радиус впереди  мин. радиус трассы  тормозов за 16 шагов  сторона  макс. риск за 15 шагов до")
    for c in allc:
        print(f"{c['twist']:5.2f} {c['episode']:7d} {c['step']:4d} {c['speed']:9.2f} {c['ahead']:15.1f} "
              f"{c['track_min']:19.1f} {c['brakes']:21d}  {c['side']:>7}  {max(c['risk']):.0%}")
    print(f"\nсредняя скорость в крутых поворотах (радиус < {SHARP}), все шаги: {np.mean(speeds):.2f}")
    print(f"доля торможений в крутых поворотах: {np.mean(brakes):.1%}")
    print(f"риск вылета в обычный момент: медиана {np.median(risks):.1%}, 95-й перцентиль {np.percentile(risks, 95):.1%}")
    if allc:
        crash_sheet(allc, args.out)


if __name__ == "__main__":
    main()
