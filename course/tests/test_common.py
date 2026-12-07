"""rlcourse.common 的小测试。"""
import os

import numpy as np
import pytest

from rlcourse.common import (aggregate, cached, disk_cache, ema, episode_to_step_curve, hash_key,
                             linear_schedule, make_rng, moving_average, pmap, spawn_seeds)
from rlcourse.common import cache as cache_mod
from rlcourse.common.replay import ReplayBuffer


def test_seeds_reproducible():
    assert spawn_seeds(1, 4) == spawn_seeds(1, 4)
    assert len(set(spawn_seeds(1, 8))) == 8
    assert make_rng(3).random() == make_rng(3).random()


def test_hash_key_stable_and_sensitive():
    a = hash_key(1, lr=0.1, arr=np.arange(3))
    assert a == hash_key(1, lr=0.1, arr=np.arange(3))
    assert a != hash_key(1, lr=0.2, arr=np.arange(3))
    assert hash_key(x={"a": 1, "b": 2}) == hash_key(x={"b": 2, "a": 1})


def test_cached_and_disk_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(cache_mod, "CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("RLCOURSE_NO_CACHE", raising=False)  # 用户设了"强制重算"也要能测缓存命中
    calls = []

    def f():
        calls.append(1)
        return np.ones(3)

    np.testing.assert_array_equal(cached("t", "x", f, lr=1), np.ones(3))
    cached("t", "x", f, lr=1)
    assert len(calls) == 1
    cached("t", "x", f, lr=2)
    cached("t", "x", f, version=2, lr=1)
    assert len(calls) == 3
    assert len(os.listdir(tmp_path / "t")) == 3

    @disk_cache("t", version=1)
    def train(seed, n=3):
        calls.append(1)
        return seed * n

    assert train(2) == 6 and train(2, n=3) == 6
    assert len(calls) == 4


def test_pmap_order_and_closure():
    k = 10
    assert pmap(lambda x: x * k, range(6), workers=3) == [0, 10, 20, 30, 40, 50]
    assert pmap(lambda x: x + 1, [1], workers=4) == [2]


def test_stats():
    runs = np.array([[0, 1, 2], [2, 3, 4]], dtype=float)
    agg = aggregate(runs)
    np.testing.assert_allclose(agg["mean"], [1, 2, 3])
    np.testing.assert_allclose(agg["lo"], [0, 1, 2])
    np.testing.assert_allclose(agg["hi"], [2, 3, 4])
    assert aggregate([[1, 2, 3], [1, 2]])["mean"].shape == (2,)
    np.testing.assert_allclose(moving_average([1, 2, 3, 4], 2), [1, 1.5, 2.5, 3.5])
    assert ema([1, 1, 1], 0.5)[-1] == pytest.approx(1)
    # 两个 episode：长度 3、2，回报 10、20
    np.testing.assert_allclose(episode_to_step_curve([10, 20], [3, 2], [1, 3, 5, 9]), [10, 10, 20, 20])


def test_schedule():
    f = linear_schedule(1.0, 0.1, 10)
    assert f(0) == 1.0 and f(10) == pytest.approx(0.1) and f(100) == pytest.approx(0.1)
    assert f(5) == pytest.approx(0.55)


def test_replay_buffer_wraps():
    buf = ReplayBuffer(5, obs_dim=2)
    for i in range(7):
        buf.add([i, i], i % 2, float(i), [i + 1, i + 1], i == 6)
    assert len(buf) == 5
    b = buf.sample(16, make_rng(0))
    assert b["obs"].shape == (16, 2) and b["act"].dtype == np.int64
    assert set(b["rew"].tolist()) <= {2.0, 3.0, 4.0, 5.0, 6.0}
    np.testing.assert_allclose(b["next_obs"][:, 0], b["obs"][:, 0] + 1)


def test_nets():
    torch = pytest.importorskip("torch")
    from rlcourse.common.nets import hard_update, mlp, soft_update, to_tensor

    torch.manual_seed(0)
    a, b = mlp(3, 2, hidden=(8,)), mlp(3, 2, hidden=(8,))
    assert a(to_tensor(np.zeros((4, 3)))).shape == (4, 2)
    hard_update(b, a)
    for pa, pb in zip(a.parameters(), b.parameters()):
        assert torch.equal(pa, pb)
    c = mlp(3, 2, hidden=(8,))
    w0 = [p.clone() for p in c.parameters()]
    soft_update(c, a, tau=0.5)
    for p0, pa, pc in zip(w0, a.parameters(), c.parameters()):
        assert torch.allclose(pc, 0.5 * p0 + 0.5 * pa)
