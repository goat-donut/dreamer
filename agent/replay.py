"""
Буфер опыта
Шаг t хранит: obs_t, действие, награду за этот переход, cont_t (0 если эпизод закончился вылетом) и is_first_t
"""
import numpy as np
import torch


class Replay:
    def __init__(self, capacity, obs_shape=(64, 64, 3)):
        self.capacity = capacity
        self.obs = np.zeros((capacity, *obs_shape), dtype=np.uint8)
        self.action = np.zeros(capacity, dtype=np.int64)
        self.reward = np.zeros(capacity, dtype=np.float32)
        self.cont = np.zeros(capacity, dtype=np.float32)
        self.is_first = np.zeros(capacity, dtype=bool)
        self.ptr = 0
        self.size = 0

    def add(self, obs, action, reward, cont, is_first):
        i = self.ptr
        self.obs[i], self.action[i], self.reward[i] = obs, action, reward
        self.cont[i], self.is_first[i] = cont, is_first
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch, length, device):

        offset = self.ptr if self.size == self.capacity else 0
        start = (offset + np.random.randint(0, self.size - length, batch)) % self.capacity
        idx = (start[:, None] + np.arange(length)) % self.capacity
        is_first = self.is_first[idx].copy()
        is_first[:, 0] = True
        to = lambda x: torch.as_tensor(x, device=device)
        return {
            "obs": to(self.obs[idx]),
            "action": to(self.action[idx]),
            "reward": to(self.reward[idx]),
            "cont": to(self.cont[idx]),
            "is_first": to(is_first),
        }

    FIELDS = ("obs", "action", "reward", "cont", "is_first")

    def save(self, path):
        n = self.size
        np.savez(path, ptr=self.ptr, size=n, **{k: getattr(self, k)[:n] for k in self.FIELDS})

    def load(self, path):
        data = np.load(path)
        n = int(data["size"])
        assert n <= self.capacity, "буфер в файле больше capacity"
        for k in self.FIELDS:
            getattr(self, k)[:n] = data[k]
        self.size, self.ptr = n, int(data["ptr"]) % self.capacity
