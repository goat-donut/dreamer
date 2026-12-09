"""
Полный цикл DreamerV3
"""
import argparse
import json
import os
import time
import uuid

import numpy as np
import torch

from agent.agent import Agent
from agent.behavior import Behavior
from agent.replay import Replay
from agent.world_model import WorldModel
from dream import dream_gif
from env.race_env import RaceEnv


def train_step(wm, wm_opt, behavior, batch):
    loss, post, metrics = wm.loss(batch)
    wm_opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(wm.parameters(), 1000.0)
    wm_opt.step()
    metrics.update(behavior.train_step(wm, post, batch["cont"]))
    return metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=300_000, help="всего шагов в среде")
    p.add_argument("--prefill", type=int, default=5000, help="шагов в среде до начала обучения")
    p.add_argument("--train-ratio", type=float, default=512, help="шагов из replay на 1 шаг среды")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--length", type=int, default=64)
    p.add_argument("--capacity", type=int, default=300_000)
    p.add_argument("--twist", type=float, nargs="+", default=[1.0], help="одно число или диапазон: --twist 0.5 2")
    p.add_argument("--save-every", type=int, default=10_000, help="шагов среды между чекпоинтами")
    p.add_argument("--hours", type=float, default=None, help="через сколько часов сохраниться и выйти")
    p.add_argument("--out", default="runs/dreamer")
    p.add_argument("--wandb", default=None, help="имя проекта wandb (без него логи только в консоль)")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    ckpt_path = os.path.join(args.out, "ckpt.pt")
    replay_path = os.path.join(args.out, "replay.npz")

    env = RaceEnv(twist=args.twist if len(args.twist) == 2 else args.twist[0])
    wm = WorldModel(env.n_actions).to(device)
    behavior = Behavior(wm.rssm.feat_dim, env.n_actions).to(device)
    wm_opt = torch.optim.Adam(wm.parameters(), lr=1e-4, eps=1e-8)
    replay = Replay(args.capacity)
    agent = Agent(wm, behavior, device)
    step, updates, budget, wandb_id = 0, 0, 0.0, None

    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device)
        wm.load_state_dict(ckpt["wm"])
        behavior.load_state_dict(ckpt["behavior"])
        wm_opt.load_state_dict(ckpt["wm_opt"])
        behavior.actor_opt.load_state_dict(ckpt["actor_opt"])
        behavior.critic_opt.load_state_dict(ckpt["critic_opt"])
        step, updates, budget = ckpt["step"], ckpt["updates"], ckpt["budget"]
        wandb_id = ckpt.get("wandb_id")
        replay.load(replay_path)
        print(f"resumed: step {step}, updates {updates}, replay {replay.size}")

    # wandb: при продолжении пишем в тот же run
    run = None
    if args.wandb:
        import wandb
        wandb_id = wandb_id or uuid.uuid4().hex[:8]
        run = wandb.init(project=args.wandb, id=wandb_id, resume="allow", dir=args.out)
        run.config.update(vars(args), allow_val_change=True)  # при дообучении настройки могут поменяться

    def wb_log(data):
        if run:
            run.log(data, step=step)

    def save():
        torch.save({"wm": wm.state_dict(), "behavior": behavior.state_dict(), "wm_opt": wm_opt.state_dict(),
                    "actor_opt": behavior.actor_opt.state_dict(), "critic_opt": behavior.critic_opt.state_dict(),
                    "step": step, "updates": updates, "budget": budget, "wandb_id": wandb_id}, ckpt_path + ".tmp")
        replay.save(replay_path + ".tmp.npz")
        os.replace(ckpt_path + ".tmp", ckpt_path)
        os.replace(replay_path + ".tmp.npz", replay_path)
        gif = os.path.join(args.out, f"dream_{step}.gif")
        dream_gif(wm, gif, device)
        if run:
            wb_log({"dream": wandb.Video(gif, format="gif")})
        print(f"saved checkpoint at step {step}", flush=True)

    ratio = args.train_ratio / (args.batch * args.length)
    log = open(os.path.join(args.out, "log.jsonl"), "a")
    t_begin = t_log = time.time()
    metrics, log_updates = [], updates

    obs, _ = env.reset()
    is_first, ep_return, ep_len = True, 0.0, 0
    replay.add(obs, 0, 0.0, 1.0, True)

    while step < args.steps:
        a = agent.act(obs, is_first)
        is_first = False
        obs, r, term, trunc, info = env.step(a)
        replay.add(obs, a, r, 0.0 if term else 1.0, False)
        step += 1
        ep_return += r
        ep_len += 1

        if term or trunc:
            rec = {"step": step, "return": round(ep_return, 2), "length": ep_len,
                   "laps": round(info["laps"], 2), "crashed": term, "twist": round(info["twist"], 2)}
            print("episode", rec, flush=True)
            log.write(json.dumps({"type": "episode", **rec}) + "\n")
            wb_log({f"episode/{k}": v for k, v in rec.items() if k != "step"})
            obs, _ = env.reset()
            agent.reset()
            is_first, ep_return, ep_len = True, 0.0, 0
            replay.add(obs, 0, 0.0, 1.0, True)


        if replay.size >= args.prefill:
            budget += ratio
            while budget >= 1:
                budget -= 1
                metrics.append(train_step(wm, wm_opt, behavior, replay.sample(args.batch, args.length, device)))
                updates += 1

        # логер
        if metrics and time.time() - t_log > 60:
            avg = {k: round(float(np.mean([m[k] for m in metrics])), 4) for k in metrics[0]}
            speed = (updates - log_updates) / (time.time() - t_log)
            print(f"step {step} updates {updates} ({speed:.2f}/s)", avg, flush=True)
            log.write(json.dumps({"type": "train", "step": step, "updates": updates, **avg}) + "\n")
            wb_log({**{f"train/{k}": v for k, v in avg.items()}, "train/updates": updates, "train/updates_per_s": speed})
            log.flush()
            metrics, log_updates, t_log = [], updates, time.time()

        if step % args.save_every == 0:
            save()
        if args.hours and time.time() - t_begin > args.hours * 3600:
            print("time limit reached")
            break

    if step % args.save_every != 0:
        save()
    log.close()
    if run:
        run.finish()


if __name__ == "__main__":
    main()
