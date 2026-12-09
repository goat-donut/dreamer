"""Скриптовые водители: для проверки среды и для сбора первых данных"""
import numpy as np


def autopilot(env, look=6, target_speed=1.3):
    """Едет на точку трассы чуть впереди"""
    t = env.track[(env.idx + look) % len(env.track)] - env.pos
    err = (np.arctan2(t[1], t[0]) - env.heading + np.pi) % (2 * np.pi) - np.pi
    if env.speed < 0.5:
        return 1
    if abs(err) > 0.12:
        return 3 if err > 0 else 4
    return 1 if env.speed < target_speed else 0


class NoisyAutopilot:
    """Автопилот с разной скоростью и случайными ошибками"""
    def __init__(self, rng):
        self.rng = rng
        self.reset()

    def reset(self):
        self.target = self.rng.uniform(0.6, 2.0)
        self.eps = self.rng.uniform(0.0, 0.1)
        self.hold, self.action = 0, 0

    def __call__(self, env):
        if self.hold > 0:
            self.hold -= 1
            return self.action
        if self.rng.random() < self.eps:
            self.action = int(self.rng.integers(env.n_actions))
            self.hold = int(self.rng.integers(1, 10))
            return self.action
        return autopilot(env, target_speed=self.target)
