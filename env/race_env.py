"""
Мини-гонка с видом сверху
    env = RaceEnv()
    obs, info = env.reset()
    obs, reward, terminated, truncated, info = env.step(action)
obs: uint8 (64, 64, 3), камера привязана к машине
Действия: 0 ничего, 1 газ, 2 тормоз, 3 влево, 4 вправо
"""
import numpy as np

from env.render import Renderer

ACTIONS = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]

WORLD = 260.0        # размер мира
TRACK_WIDTH = 12.0
SPACING = 2.0        # шаг точек трассы
MIN_RADIUS = 9.0     # самый крутой допустимый поворот

MAX_SPEED = 2.0
ACCEL = 0.06
BRAKE = 0.12
DRAG = 0.985
TURN = 0.07


class RaceEnv:
    def __init__(self, obs_size=64, view=40.0, max_steps=1000, twist=1.0,
                 track_seed=None, seed=None):
        # twist: 0 круг, 1 средне, 2 максимально извилисто
        self.obs_size = obs_size
        self.max_steps = max_steps
        self.twist = twist
        self.track_seed = track_seed
        self.rng = np.random.default_rng(seed)
        self.n_actions = len(ACTIONS)
        self.track = np.zeros((0, 2))
        self.renderer = Renderer(WORLD, TRACK_WIDTH, view, MAX_SPEED)

    def reset(self):
        if len(self.track) == 0 or self.track_seed is None:
            s = self.track_seed if self.track_seed is not None else self.rng.integers(1 << 31)
            lo, hi = np.broadcast_to(self.twist, 2)
            self.cur_twist = float(self.rng.uniform(lo, hi))
            self.track = make_track(np.random.default_rng(s), self.cur_twist)
            self.renderer.set_track(self.track)

        n = len(self.track)
        self.idx = int(self.rng.integers(n))
        p, q = self.track[self.idx], self.track[(self.idx + 1) % n]
        self.pos = p.copy()
        self.heading = float(np.arctan2(q[1] - p[1], q[0] - p[0]))
        self.speed = 0.0
        self.steps = 0
        self.progress = 0
        return self._obs(), self._info()

    def step(self, action):
        if not 0 <= int(action) < len(ACTIONS):  # иначе -1 молча станет последним действием
            raise ValueError(f"действие {action} вне 0..{len(ACTIONS) - 1}")
        gas, steer = ACTIONS[int(action)]
        if gas > 0:
            self.speed += ACCEL
        elif gas < 0:
            self.speed -= BRAKE
        self.speed = float(np.clip(self.speed * DRAG, 0.0, MAX_SPEED))
        self.heading += steer * TURN * min(1.0, self.speed / 0.6)
        self.pos += self.speed * np.array([np.cos(self.heading), np.sin(self.heading)])
        self.steps += 1


        n = len(self.track)
        window = (self.idx + np.arange(-10, 11)) % n
        d = np.linalg.norm(self.track[window] - self.pos, axis=1)
        new_idx = int(window[np.argmin(d)])
        delta = (new_idx - self.idx + n // 2) % n - n // 2
        self.idx = new_idx
        self.progress += delta

        reward = delta * SPACING * 0.1
        terminated = bool(d.min() > TRACK_WIDTH / 2)
        if terminated:
            reward -= 5.0
        truncated = self.steps >= self.max_steps
        return self._obs(), reward, terminated, truncated, self._info()

    def _obs(self):
        return self.renderer.view(self.pos, self.heading, self.speed, self.obs_size)

    def _info(self):
        return {"speed": self.speed, "laps": self.progress / len(self.track), "twist": self.cur_twist}


def make_track(rng, twist):
    """Круг, радиус которого меняется суммой синусов"""
    theta = np.linspace(0, 2 * np.pi, 1440, endpoint=False)
    k = np.arange(2, 5 + round(3 * twist))  # частоты волн
    wiggle = (rng.uniform(-1, 1, len(k)) / k) @ np.sin(k[:, None] * theta + rng.uniform(0, 2 * np.pi, (len(k), 1)))
    amp = 0.4 * twist
    while True:
        r = np.maximum(1 + amp * wiggle, 0.15)
        r *= 112.0 / r.max()  # вписать в мир
        track = resample(WORLD / 2 + r[:, None] * np.stack([np.cos(theta), np.sin(theta)], 1))
        if min_turn_radius(track) >= MIN_RADIUS:
            return track
        amp *= 0.9


def resample(pts):
    """Точки замкнутой кривой с равным шагом SPACING"""
    closed = np.vstack([pts, pts[:1]])
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))])
    si = np.arange(0, s[-1] - SPACING / 2, SPACING)
    return np.stack([np.interp(si, s, closed[:, 0]), np.interp(si, s, closed[:, 1])], 1)


def min_turn_radius(track):
    d = np.roll(track, -1, 0) - track
    ang = np.arctan2(d[:, 1], d[:, 0])
    turn = np.abs((np.roll(ang, -1) - ang + np.pi) % (2 * np.pi) - np.pi)
    return SPACING / max(turn.max(), 1e-9)
