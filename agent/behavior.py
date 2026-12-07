"""
Актoр и критик DreamerV3: учатся только в воображении модели мира
"""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from agent.world_model import mlp, symexp, symlog


class Behavior(nn.Module):
    def __init__(self, feat_dim, n_actions, horizon=15, gamma=0.997, lam=0.95,
                 entropy=3e-4, lr=3e-5, eps=0.01):
        super().__init__()
        self.n_actions, self.horizon = n_actions, horizon
        self.gamma, self.lam, self.entropy, self.eps = gamma, lam, entropy, eps
        self.actor = mlp(feat_dim, n_actions)
        self.critic = mlp(feat_dim, 1)
        self.target = copy.deepcopy(self.critic).requires_grad_(False)
        self.register_buffer("ret_scale", torch.ones(()))
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr, eps=1e-5)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=lr, eps=1e-5)

    def policy(self, feat):
        probs = (1 - self.eps) * self.actor(feat).softmax(-1) + self.eps / self.n_actions
        return torch.distributions.Categorical(probs=probs)

    @torch.no_grad()
    def act(self, feat, greedy=False):
        dist = self.policy(feat)
        return dist.probs.argmax(-1) if greedy else dist.sample()

    def value(self, feat):
        return symexp(self.critic(feat).squeeze(-1))

    @torch.no_grad()
    def imagine(self, wm, start):
        """Воображаем horizon шагов из start. feats: (H+1, N, F), actions: (H, N)"""
        state = start
        feats, actions = [wm.rssm.feat(state)], []
        for _ in range(self.horizon):
            a = self.policy(feats[-1]).sample()
            state = wm.rssm.img_step(state, F.one_hot(a, self.n_actions).float())
            feats.append(wm.rssm.feat(state))
            actions.append(a)
        return torch.stack(feats), torch.stack(actions)

    def train_step(self, wm, post, cont):
        start = {k: post[k].detach().flatten(0, 1) for k in ("deter", "stoch")}
        feats, actions = self.imagine(wm, start)

        with torch.no_grad():
            reward = symexp(wm.reward(feats[1:]).squeeze(-1))
            c = torch.sigmoid(wm.cont(feats[1:]).squeeze(-1))
            c = torch.cat([cont.flatten()[None], c])
            weight = torch.cumprod(c, 0)
            value = self.value(feats)

            ret = [value[-1]]
            for t in reversed(range(self.horizon)):
                nxt = (1 - self.lam) * value[t + 1] + self.lam * ret[0]
                ret.insert(0, reward[t] + self.gamma * c[t + 1] * nxt)
            ret = torch.stack(ret[:-1])

            flat = ret.flatten().float().cpu()
            spread = torch.quantile(flat, 0.95) - torch.quantile(flat, 0.05)
            self.ret_scale.mul_(0.99).add_(0.01 * spread.to(self.ret_scale.device))
            adv = (ret - value[:-1]) / self.ret_scale.clamp(min=1.0)
            w = weight[:-1]

        # actor
        dist = self.policy(feats[:-1])
        actor_loss = -(w * (dist.log_prob(actions) * adv + self.entropy * dist.entropy())).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), 100.0)
        self.actor_opt.step()

        # critic
        pred = self.critic(feats[:-1]).squeeze(-1)
        with torch.no_grad():
            target = self.target(feats[:-1]).squeeze(-1)
        critic_loss = (w * ((pred - symlog(ret)) ** 2 + (pred - target) ** 2)).mean()
        self.critic_opt.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), 100.0)
        self.critic_opt.step()

        with torch.no_grad():
            for p, tp in zip(self.critic.parameters(), self.target.parameters()):
                tp.lerp_(p, 0.02)

        return {"actor_loss": actor_loss.item(), "critic_loss": critic_loss.item(),
                "return": ret.mean().item(), "value": value.mean().item(),
                "entropy": dist.entropy().mean().item(), "ret_scale": self.ret_scale.item()}
