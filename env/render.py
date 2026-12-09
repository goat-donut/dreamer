"""Рисование трассы и машины. Используется средой для obs и отдельно для красивых кадров."""
import numpy as np

MAP_RES = 4  # клеток карты на единицу мира
KERB = 1.0   # ширина бордюра

GRASS_DARK, GRASS_LIGHT, ROAD, KERB_RED, KERB_WHITE, START = range(6)
PALETTE = np.array([
    [52, 120, 52],
    [64, 140, 64],
    [95, 95, 100],
    [210, 50, 50],
    [235, 235, 235],
    [250, 250, 250],
], dtype=np.uint8)
CAR_COLOR = (230, 40, 40)
CAR_GLASS = (40, 40, 60)
SPEED_BAR = (255, 220, 0)


class Renderer:
    def __init__(self, world, track_width, view, max_speed):
        self.world = world
        self.half = track_width / 2
        self.view_size = view
        self.max_speed = max_speed
        self.map = np.zeros((1, 1), dtype=np.uint8)

    def set_track(self, center):
        """Растеризует трассу в карту индексов палитры"""
        size = int(self.world * MAP_RES)
        dist = np.full((size, size), np.inf, dtype=np.float32)
        nearest = np.zeros((size, size), dtype=np.int32)
        rad = int((self.half + 2) * MAP_RES)
        for i, (x, y) in enumerate(center):
            cx, cy = int(x * MAP_RES), int(y * MAP_RES)
            x0, x1 = max(cx - rad, 0), min(cx + rad + 1, size)
            y0, y1 = max(cy - rad, 0), min(cy + rad + 1, size)
            ys, xs = np.mgrid[y0:y1, x0:x1]
            d = np.hypot((xs + 0.5) / MAP_RES - x, (ys + 0.5) / MAP_RES - y)
            closer = d < dist[y0:y1, x0:x1]
            dist[y0:y1, x0:x1][closer] = d[closer]
            nearest[y0:y1, x0:x1][closer] = i

        ys, xs = np.mgrid[0:size, 0:size]
        checker = (xs // (4 * MAP_RES) + ys // (4 * MAP_RES)) % 2
        m = np.where(checker == 0, GRASS_DARK, GRASS_LIGHT).astype(np.uint8)
        m[dist < self.half] = ROAD
        kerb = (dist >= self.half - KERB) & (dist < self.half)
        m[kerb] = np.where(nearest[kerb] // 2 % 2 == 0, KERB_RED, KERB_WHITE)
        m[(dist < self.half - KERB) & (nearest == 0)] = START
        self.map = m

    def _lookup(self, x, y):
        size = self.map.shape[0]
        cx = np.floor(x * MAP_RES).astype(np.int64)
        cy = np.floor(y * MAP_RES).astype(np.int64)
        inside = (cx >= 0) & (cx < size) & (cy >= 0) & (cy < size)
        out = np.full(x.shape, GRASS_DARK, dtype=np.uint8)
        out[inside] = self.map[cy[inside], cx[inside]]
        return out

    def view(self, pos, heading, speed, size):
        px = (np.arange(size) + 0.5) / size
        LX, LY = np.meshgrid((px - 0.5) * self.view_size, (0.75 - px) * self.view_size)
        c, s = np.cos(heading), np.sin(heading)
        wx = pos[0] + LY * c + LX * s
        wy = pos[1] + LY * s - LX * c
        img = PALETTE[self._lookup(wx, wy)]

        img[(np.abs(LX) < 0.8) & (np.abs(LY) < 1.4)] = CAR_COLOR
        img[(np.abs(LX) < 0.55) & (LY > 0.1) & (LY < 0.7)] = CAR_GLASS

        h = max(2, size // 24)
        img[-h:] = 0
        img[-h:, :int(size * speed / self.max_speed)] = SPEED_BAR
        return img

    def overview(self, pos, size):
        """Вся трасса сверху с точкой-машиной"""
        idx = (np.arange(size) * self.map.shape[0] / size).astype(int)
        img = PALETTE[self.map[np.ix_(idx, idx)]][::-1].copy()
        cx = int(pos[0] / self.world * size)
        cy = size - 1 - int(pos[1] / self.world * size)
        img[max(cy - 3, 0):cy + 4, max(cx - 3, 0):cx + 4] = CAR_COLOR
        return img
