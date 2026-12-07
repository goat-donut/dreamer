"""
Агент в реальной среде
Хранит состояние RSSM между шагами
"""
import torch
import torch.nn.functional as F


class Agent:
    def __init__(self, wm, behavior, device):
        self.wm, self.behavior, self.device = wm, behavior, device
        self.reset()

    def reset(self):
        self.state = self.wm.rssm.initial(1, self.device)
        self.prev_action = 0

    @torch.no_grad()
    def act(self, obs, is_first, greedy=False):
        obs = torch.as_tensor(obs, device=self.device)[None]
        action = F.one_hot(torch.tensor([self.prev_action], device=self.device), self.wm.n_actions).float()
        is_first = torch.tensor([is_first], device=self.device)
        self.state, _ = self.wm.rssm.obs_step(self.state, action, self.wm.encoder(obs), is_first)
        a = int(self.behavior.act(self.wm.rssm.feat(self.state), greedy)[0])
        self.prev_action = a
        return a
