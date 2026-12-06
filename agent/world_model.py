"""
Модель мира DreamerV3 (упрощённая): энкодер -> RSSM -> декодер + головы награды и продолжения
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def symlog(x):
    return torch.sign(x) * torch.log1p(x.abs())


def symexp(x):
    return torch.sign(x) * torch.expm1(x.abs())


def mlp(inp, out, hidden=512, layers=2):
    mods, d = [], inp
    for _ in range(layers):
        mods += [nn.Linear(d, hidden, bias=False), nn.LayerNorm(hidden), nn.SiLU()]
        d = hidden
    return nn.Sequential(*mods, nn.Linear(d, out))


class ChannelNorm(nn.LayerNorm):
    """LayerNorm по каналам для картинок (B, C, H, W)"""
    def forward(self, x):
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class Encoder(nn.Module):
    """64x64x3 -> вектор. 4 свёртки с шагом 2: 64 -> 32 -> 16 -> 8 -> 4"""
    def __init__(self, depth=32):
        super().__init__()
        layers, c_in = [], 3
        for i in range(4):
            c = depth * 2 ** i
            layers += [nn.Conv2d(c_in, c, 4, 2, 1, bias=False), ChannelNorm(c), nn.SiLU()]
            c_in = c
        self.net = nn.Sequential(*layers)
        self.out_dim = c_in * 4 * 4

    def forward(self, obs):  # (..., 64, 64, 3) uint8
        lead = obs.shape[:-3]
        x = obs.reshape(-1, *obs.shape[-3:]).permute(0, 3, 1, 2).float() / 255 - 0.5
        return self.net(x).reshape(*lead, -1)


class Decoder(nn.Module):
    """Вектор состояния -> картинка 64x64x3 (в масштабе [-0.5, 0.5])"""
    def __init__(self, feat_dim, depth=32):
        super().__init__()
        self.c = depth * 8
        self.fc = nn.Linear(feat_dim, self.c * 4 * 4)
        layers, c_in = [], self.c
        for i in (2, 1, 0):
            c = depth * 2 ** i
            layers += [nn.ConvTranspose2d(c_in, c, 4, 2, 1, bias=False), ChannelNorm(c), nn.SiLU()]
            c_in = c
        self.net = nn.Sequential(*layers, nn.ConvTranspose2d(c_in, 3, 4, 2, 1))

    def forward(self, feat):
        lead = feat.shape[:-1]
        x = self.fc(feat.reshape(-1, feat.shape[-1])).reshape(-1, self.c, 4, 4)
        return self.net(x).permute(0, 2, 3, 1).reshape(*lead, 64, 64, 3)


class RSSM(nn.Module):
    def __init__(self, embed_dim, n_actions, deter=512, stoch=32, classes=32, hidden=512, unimix=0.01):
        super().__init__()
        self.deter, self.stoch, self.classes, self.unimix = deter, stoch, classes, unimix
        self.feat_dim = deter + stoch * classes
        self.img_in = nn.Sequential(nn.Linear(stoch * classes + n_actions, hidden, bias=False),
                                    nn.LayerNorm(hidden), nn.SiLU())
        self.gru = nn.GRUCell(hidden, deter)
        self.prior_net = mlp(deter, stoch * classes, hidden, layers=1)
        self.post_net = mlp(deter + embed_dim, stoch * classes, hidden, layers=1)

    def initial(self, batch, device):
        return {"deter": torch.zeros(batch, self.deter, device=device),
                "stoch": torch.zeros(batch, self.stoch * self.classes, device=device)}

    @staticmethod
    def feat(state):
        return torch.cat([state["deter"], state["stoch"]], -1)

    def _logp(self, logits):
        probs = logits.reshape(*logits.shape[:-1], self.stoch, self.classes).softmax(-1)
        return ((1 - self.unimix) * probs + self.unimix / self.classes).log()

    def _sample(self, logp):
        probs = logp.exp()
        idx = torch.multinomial(probs.reshape(-1, self.classes), 1).reshape(probs.shape[:-1])
        onehot = F.one_hot(idx, self.classes).float()
        return (onehot + probs - probs.detach()).flatten(-2)

    def img_step(self, state, action):
        """Шаг воображения: (состояние, действие) -> prior следующего состояния"""
        x = self.img_in(torch.cat([state["stoch"], action], -1))
        deter = self.gru(x, state["deter"])
        logp = self._logp(self.prior_net(deter))
        return {"deter": deter, "stoch": self._sample(logp), "logp": logp}

    def obs_step(self, state, action, embed, is_first):
        """Шаг с реальным кадром: prior и posterior (на начале эпизода состояние обнуляется)"""
        keep = (~is_first).float().unsqueeze(-1)
        state = {"deter": state["deter"] * keep, "stoch": state["stoch"] * keep}
        prior = self.img_step(state, action * keep)
        logp = self._logp(self.post_net(torch.cat([prior["deter"], embed], -1)))
        post = {"deter": prior["deter"], "stoch": self._sample(logp), "logp": logp}
        return post, prior

    def observe(self, embed, action, is_first, state=None):
        """Прогон по последовательности (B, T, ...). Возвращает posterior и prior для всех шагов"""
        if state is None:
            state = self.initial(embed.shape[0], embed.device)
        posts, priors = [], []
        for t in range(embed.shape[1]):
            state, prior = self.obs_step(state, action[:, t], embed[:, t], is_first[:, t])
            posts.append(state)
            priors.append(prior)
        stack = lambda xs: {k: torch.stack([x[k] for x in xs], 1) for k in xs[0]}
        return stack(posts), stack(priors)


def kl(logp, logq):
    """KL(p || q) для 32 категориальных, суммарно"""
    return (logp.exp() * (logp - logq)).sum((-2, -1))


class WorldModel(nn.Module):
    def __init__(self, n_actions):
        super().__init__()
        self.n_actions = n_actions
        self.encoder = Encoder()
        self.rssm = RSSM(self.encoder.out_dim, n_actions)
        fd = self.rssm.feat_dim
        self.decoder = Decoder(fd)
        self.reward = mlp(fd, 1)
        self.cont = mlp(fd, 1)

    def loss(self, batch):
        embed = self.encoder(batch["obs"])
        action = F.one_hot(batch["action"], self.n_actions).float()
        post, prior = self.rssm.observe(embed, action, batch["is_first"])
        feat = self.rssm.feat(post)

        target = batch["obs"].float() / 255 - 0.5
        recon = ((self.decoder(feat) - target) ** 2).sum((-3, -2, -1))
        reward = (self.reward(feat).squeeze(-1) - symlog(batch["reward"])) ** 2
        cont = F.binary_cross_entropy_with_logits(self.cont(feat).squeeze(-1), batch["cont"], reduction="none")

        dyn = kl(post["logp"].detach(), prior["logp"]).clamp(min=1.0)
        rep = kl(post["logp"], prior["logp"].detach()).clamp(min=1.0)

        loss = (recon + reward + cont + 0.5 * dyn + 0.1 * rep).mean()
        metrics = {"loss": loss, "recon": recon.mean(), "reward": reward.mean(),
                   "cont": cont.mean(), "kl": dyn.mean()}
        return loss, post, {k: v.item() for k, v in metrics.items()}

    @torch.no_grad()
    def open_loop(self, obs, action, is_first, context):
        """Смотрит первые context кадров, дальше воображает по заданным действиям.
        Возвращает картинки uint8 (B, T, 64, 64, 3): context реконструкций + воображение"""
        action = F.one_hot(action, self.n_actions).float()
        embed = self.encoder(obs[:, :context])
        post, _ = self.rssm.observe(embed, action[:, :context], is_first[:, :context])
        frames = [self.decoder(self.rssm.feat(post))]
        state = {k: post[k][:, -1] for k in ("deter", "stoch")}
        for t in range(context, obs.shape[1]):
            state = self.rssm.img_step(state, action[:, t])
            frames.append(self.decoder(self.rssm.feat(state))[:, None])
        img = torch.cat(frames, 1)
        return ((img + 0.5).clamp(0, 1) * 255).to(torch.uint8)
