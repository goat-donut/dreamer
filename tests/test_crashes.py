"""Разбор вылетов: сторона поворота и радиусы на простой круговой трассе"""
import numpy as np

from env.race_env import SPACING
from scripts.crashes import crash_side, radii


def circle(r=50.0, n=200):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return r * np.stack([np.cos(a), np.sin(a)], 1)  # против часовой: всё время налево


def test_crash_side_on_circle():
    track = circle()
    assert crash_side(track, np.array([40.0, 0.0])) == "inner"
    assert crash_side(track, np.array([60.0, 0.0])) == "outer"
    # тот же круг по часовой: внутренняя и внешняя стороны меняются местами
    assert crash_side(track[::-1].copy(), np.array([40.0, 0.0])) == "inner"


def test_radii_on_circle():
    # radii считает, что точки трассы идут с шагом SPACING, как в среде
    r = 200 * SPACING / (2 * np.pi)
    assert np.allclose(radii(circle(r, 200)), r, rtol=0.01)
