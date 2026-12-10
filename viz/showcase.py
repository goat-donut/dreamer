"""
Красивые gif для показа: что агент видит и что он воображает
"""
import argparse
import os

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from env.race_env import RaceEnv
from scripts.eval import load_agent

BG = (24, 24, 28)
WHITE = (235, 235, 235)
FONT = ImageFont.load_default(size=16)


def decode(wm, feat):
    """Состояния модели мира"""
    img = wm.decoder(feat)
    return ((img + 0.5).clamp(0, 1) * 255).to(torch.uint8).cpu().numpy()


def panel(canvas, img, xy, size, label):
    """Вставить кадр, увеличенный до size, с подписью сверху"""
    canvas.paste(Image.fromarray(img).resize((size, size), Image.NEAREST), xy)
    ImageDraw.Draw(canvas).text((xy[0] + 4, xy[1] + 2), label, WHITE, font=FONT)


def save_gif(frames, path, ms):
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=ms, loop=0)
    print(f"{path}: {len(frames)} кадров")


@torch.no_grad()
def drive_gif(agent, path, twist=2.0, seed=7, steps=250, ahead=(1, 5, 10, 15)):
    wm, beh = agent.wm, agent.behavior
    env = RaceEnv(twist=twist, seed=seed)
    obs, _ = env.reset()
    agent.reset()
    P, half = 256, 128
    frames = []

    for t in range(steps):
        a = agent.act(obs, t == 0)

        # из текущего состояния актёр 15 шагов едет во сне
        feats, _ = beh.imagine(wm, {k: agent.state[k] for k in ("deter", "stoch")})
        dream = decode(wm, feats[list(ahead), 0])
        risk = 1 - torch.sigmoid(wm.cont(feats[1:, 0])).prod().item()

        canvas = Image.new("RGB", (3 * P + 40, P + 50), BG)
        panel(canvas, env.renderer.overview(env.pos, P), (10, 10), P, "track")
        panel(canvas, obs, (P + 20, 10), P, "camera (real)")
        for i, k in enumerate(ahead):
            panel(canvas, dream[i], (2 * P + 30 + i % 2 * half, 10 + i // 2 * half), half, f"dream +{k}")
        ImageDraw.Draw(canvas).text((2 * P + 30, P + 20), f"crash risk (15 steps): {risk:.0%}", WHITE, font=FONT)
        frames.append(canvas)

        obs, _, term, trunc, _ = env.step(a)
        if term or trunc:
            break
    save_gif(frames, path, 60)


@torch.no_grad()
def futures_gif(agent, path, twist=1.5, seed=3, warmup=60, n=4, horizon=90):
    """Едем warmup шагов по-настоящему, дальше из этого момента n разных снов"""
    wm, beh = agent.wm, agent.behavior
    env = RaceEnv(twist=twist, seed=seed)
    obs, _ = env.reset()
    agent.reset()
    real = []
    for t in range(warmup + horizon):
        a = agent.act(obs, t == 0)
        if t == warmup:
            state = {k: agent.state[k].repeat(n, 1) for k in ("deter", "stoch")}
        if t >= warmup:
            real.append(obs)
        obs, _, term, _, _ = env.step(a)
        if term:
            break

    feats = []
    for _ in range(horizon):
        a = beh.policy(wm.rssm.feat(state)).sample()
        state = wm.rssm.img_step(state, F.one_hot(a, wm.n_actions).float())
        feats.append(wm.rssm.feat(state))
    dreams = decode(wm, torch.stack(feats))  # (horizon, n, 64, 64, 3)

    P = 192
    frames = []
    for t in range(min(horizon, len(real))):
        canvas = Image.new("RGB", ((n + 1) * (P + 10) + 10, P + 20), BG)
        panel(canvas, real[t], (10, 10), P, "real")
        for i in range(n):
            panel(canvas, dreams[t, i], ((i + 1) * (P + 10) + 10, 10), P, f"dream {i + 1}")
        frames.append(canvas)
    save_gif(frames, path, 60)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("--out", default="media")
    args = p.parse_args()

    torch.manual_seed(0)
    agent, _ = load_agent(args.ckpt, "cpu")
    agent.wm.eval()
    os.makedirs(args.out, exist_ok=True)
    drive_gif(agent, os.path.join(args.out, "drive.gif"))
    futures_gif(agent, os.path.join(args.out, "futures.gif"))


if __name__ == "__main__":
    main()
