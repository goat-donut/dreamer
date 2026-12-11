"""Агент: формы тензоров, шаг обучения, буфер опыта, чекпоинт"""
import numpy as np
import pytest
import torch

from agent.agent import Agent
from agent.behavior import Behavior
from agent.replay import Replay
from agent.world_model import WorldModel, symexp, symlog
from env.race_env import RaceEnv
from scripts.eval import load_agent
from scripts.train import train_step

B, T = 2, 8


@pytest.fixture(scope="module")
def models():
    torch.manual_seed(0)
    wm = WorldModel(n_actions=5)
    return wm, Behavior(wm.rssm.feat_dim, 5)


def filled_replay(n=200, seed=0):
    env, rng = RaceEnv(seed=seed), np.random.default_rng(seed)
    replay = Replay(1000)
    obs, _ = env.reset()
    replay.add(obs, 0, 0.0, 1.0, True)
    for _ in range(n):
        obs, r, term, trunc, _ = env.step(int(rng.integers(5)))
        replay.add(obs, 0, r, 0.0 if term else 1.0, False)
        if term or trunc:
            obs, _ = env.reset()
            replay.add(obs, 0, 0.0, 1.0, True)
    return replay


def test_symlog_inverse():
    x = torch.tensor([-1000.0, -1.0, 0.0, 0.5, 200.0])
    assert torch.allclose(symexp(symlog(x)), x, rtol=1e-5)


def test_imagine_shapes(models):
    wm, beh = models
    start = wm.rssm.initial(3, "cpu")
    feats, actions = beh.imagine(wm, start)
    assert feats.shape == (beh.horizon + 1, 3, wm.rssm.feat_dim)
    assert actions.shape == (beh.horizon, 3)
    assert actions.min() >= 0 and actions.max() < 5


def test_agent_drives_one_episode_piece(models):
    # основной сценарий в реальной среде
    wm, beh = models
    agent, env = Agent(wm, beh, "cpu"), RaceEnv(seed=0)
    obs, _ = env.reset()
    for t in range(20):
        a = agent.act(obs, t == 0)
        assert isinstance(a, int) and 0 <= a < 5
        obs, *_ = env.step(a)
    assert agent.state["deter"].abs().sum() > 0
    agent.reset()
    assert agent.state["deter"].abs().sum() == 0 and agent.prev_action == 0


def test_train_step_lowers_world_model_loss():
    # на одном и том же батче модель мира должна быстро переобучиться
    torch.manual_seed(0)
    np.random.seed(0)
    wm = WorldModel(n_actions=5)
    beh = Behavior(wm.rssm.feat_dim, 5)
    opt = torch.optim.Adam(wm.parameters(), lr=3e-4)
    batch = filled_replay().sample(B, T, "cpu")
    first = train_step(wm, opt, beh, batch)
    for _ in range(15):
        last = train_step(wm, opt, beh, batch)
    for v in last.values():
        assert np.isfinite(v)
    assert last["recon"] < 0.7 * first["recon"]


def test_replay_windows_are_contiguous():
    # граница: буфер переполнен и пишет по кругу, отрезки не должны перескакивать через место записи
    replay = Replay(20, obs_shape=(1,))
    for i in range(53):
        replay.add([i % 256], i, float(i), 1.0, False)
    np.random.seed(0)
    batch = replay.sample(64, 5, "cpu")
    steps = batch["action"].numpy()
    assert (np.diff(steps, axis=1) == 1).all()
    assert steps.min() >= 53 - 20
    assert batch["is_first"][:, 0].all()


def test_replay_save_load(tmp_path):
    replay = filled_replay(50)
    replay.save(tmp_path / "r.npz")
    other = Replay(1000)
    other.load(tmp_path / "r.npz")
    assert other.size == replay.size and other.ptr == replay.ptr
    assert np.array_equal(other.obs[:other.size], replay.obs[:replay.size])
    with pytest.raises(AssertionError):
        Replay(10).load(tmp_path / "r.npz")  # не влезает в маленький буфер


def save_ckpt(path, wm, beh, **extra):
    torch.save({"wm": wm.state_dict(), "behavior": beh.state_dict(), "step": 7, **extra}, path)


def test_checkpoint_roundtrip(models, tmp_path):
    wm, beh = models
    save_ckpt(tmp_path / "ckpt.pt", wm, beh)
    agent, step = load_agent(tmp_path / "ckpt.pt", "cpu")
    assert step == 7
    for a, b in zip(wm.state_dict().values(), agent.wm.state_dict().values()):
        assert torch.equal(a, b)


def test_checkpoint_failures(models, tmp_path):
    wm, beh = models
    with pytest.raises(FileNotFoundError):
        load_agent(tmp_path / "missing.pt", "cpu")

    (tmp_path / "broken.pt").write_bytes(b"not a checkpoint")
    with pytest.raises(Exception):
        load_agent(tmp_path / "broken.pt", "cpu")

    # чекпоинт от модели с другим числом действий не должен загрузиться молча
    other = WorldModel(n_actions=6)
    save_ckpt(tmp_path / "other.pt", other, Behavior(other.rssm.feat_dim, 6))
    with pytest.raises(RuntimeError):
        load_agent(tmp_path / "other.pt", "cpu")
