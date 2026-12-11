"""Среда: основной сценарий, границы извилистости и длины эпизода, вылет, плохое действие"""
import numpy as np
import pytest

from env.autopilot import autopilot
from env.race_env import MIN_RADIUS, WORLD, RaceEnv, min_turn_radius


def test_reset_and_step_contract():
    env = RaceEnv(seed=0)
    obs, info = env.reset()
    assert obs.shape == (64, 64, 3) and obs.dtype == np.uint8
    assert set(info) == {"speed", "laps", "twist"}
    obs, r, term, trunc, info = env.step(1)
    assert obs.shape == (64, 64, 3)
    assert isinstance(r, float) and isinstance(term, bool) and isinstance(trunc, bool)


def test_same_seed_same_tracks():
    # на этом держится честное сравнение стратегий в scripts.eval
    a, b = RaceEnv(twist=1.5, seed=123), RaceEnv(twist=1.5, seed=123)
    for _ in range(3):
        oa, _ = a.reset()
        ob, _ = b.reset()
        assert np.array_equal(a.track, b.track) and np.array_equal(oa, ob)


@pytest.mark.parametrize("twist", [0.0, 0.5, 2.0])
def test_track_limits(twist):
    # даже самая извилистая трасса без поворотов круче MIN_RADIUS и внутри мира
    env = RaceEnv(twist=twist, seed=1)
    for _ in range(5):
        env.reset()
        assert min_turn_radius(env.track) >= MIN_RADIUS
        assert env.track.min() > 0 and env.track.max() < WORLD


def test_twist_range():
    env = RaceEnv(twist=(0.5, 2.0), seed=2)
    seen = [env.reset()[1]["twist"] for _ in range(50)]
    assert 0.5 <= min(seen) and max(seen) <= 2.0
    assert max(seen) - min(seen) > 0.5  # действительно случайная, а не одна и та же


def test_truncation_at_max_steps():
    env = RaceEnv(max_steps=50, seed=3)
    env.reset()
    for t in range(50):
        _, _, term, trunc, _ = env.step(autopilot(env))
        assert not term
        assert trunc == (t == 49)


def test_crash_penalty():
    # газ и всё время влево: машина уходит с трассы
    env = RaceEnv(seed=4)
    env.reset()
    for _ in range(300):
        _, r, term, _, _ = env.step(1 if env.speed < 1.0 else 3)
        if term:
            break
    assert term
    assert r <= -5.0 + 1.0  # штраф -5 плюс прогресс за последний шаг


def test_reward_is_progress():
    # автопилот едет вперёд, значит награда и пройденные круги положительные
    env = RaceEnv(seed=5)
    env.reset()
    total = sum(env.step(autopilot(env))[1] for _ in range(300))
    _, _, _, _, info = env.step(0)
    assert total > 0
    assert info["laps"] > 0


@pytest.mark.parametrize("action", [-1, 5, 100])
def test_invalid_action(action):
    env = RaceEnv(seed=6)
    env.reset()
    with pytest.raises(ValueError):
        env.step(action)
