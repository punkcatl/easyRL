"""08 课 DQN 的正确性测试（小规模，总时长约 30 s 内）。

验证的性质：
  1. Q 网络前向维度；Huber 损失的数值与梯度（对照公式和 torch.smooth_l1_loss）；
  2. TD 目标：终止时只取 r，截断/未结束时 r + γ max Q⁻；
  3. 目标网络：梯度更新不改动它，每 C 次更新整体同步一次；
  4. 在已知最优解的链式 MDP 上，反复做 DQN 更新得到的 Q 收敛到值迭代的 Q*（贝尔曼最优方程残差≈0）；
  5. 截断不能当终止：只截断、从不终止的环境里，学到的 Q ≈ 1/(1-γ)，而不是"剩余步数"；
  6. 完整训练循环能在链式环境上学会最优策略；同一 seed 结果逐位可复现；
  7. 批量贪心评估与逐个 episode 的评估结果完全一致；ε 日程端点正确。
"""
import gymnasium as gym
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from gymnasium import spaces

from rlcourse.algos.dqn import (DQNAgent, DQNConfig, evaluate, evaluate_greedy, huber, make_env, make_eps_fn,
                                make_q_net, td_targets, train_dqn)
from rlcourse.common import set_torch_threads

set_torch_threads(1)

N_CHAIN = 5          # 状态 0..4，4 是终点
GAMMA = 0.9


class ChainEnv(gym.Env):
    """确定性链：动作 0 左移、1 右移；到达最右端奖励 1 并终止，其余每步奖励 0。观测为 one-hot。"""

    def __init__(self):
        self.observation_space = spaces.Box(0.0, 1.0, shape=(N_CHAIN,), dtype=np.float32)
        self.action_space = spaces.Discrete(2)
        self.s = 0

    def _obs(self):
        o = np.zeros(N_CHAIN, dtype=np.float32)
        o[self.s] = 1.0
        return o

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.s = 0
        return self._obs(), {}

    def step(self, a):
        self.s = max(0, self.s - 1) if a == 0 else self.s + 1
        term = self.s == N_CHAIN - 1
        return self._obs(), float(term), term, False, {}


class AlwaysTruncEnv(gym.Env):
    """只有一个状态、每步奖励 1、永不终止；靠 TimeLimit 每 5 步截断一次。正确的 Q = 1/(1-γ)。"""

    def __init__(self):
        self.observation_space = spaces.Box(0.0, 2.0, shape=(1,), dtype=np.float32)
        self.action_space = spaces.Discrete(2)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.ones(1, dtype=np.float32), {}

    def step(self, a):
        return np.ones(1, dtype=np.float32), 1.0, False, False, {}


class TermEvery5Env(AlwaysTruncEnv):
    """同上，但第 5 步返回 terminated（模拟"把截断误当终止"的错误实现）。"""

    def reset(self, *, seed=None, options=None):
        self.k = 0
        return super().reset(seed=seed)

    def step(self, a):
        self.k += 1
        return np.ones(1, dtype=np.float32), 1.0, self.k >= 5, False, {}


gym.register("Chain08-v0", entry_point=ChainEnv, max_episode_steps=20)
gym.register("AlwaysTrunc08-v0", entry_point=AlwaysTruncEnv, max_episode_steps=5)
gym.register("TermEvery508-v0", entry_point=TermEvery5Env)


def chain_q_star():
    """值迭代求链式 MDP 的 Q*（终点状态的 Q 无定义，置 0）。"""
    Q = np.zeros((N_CHAIN, 2))
    for _ in range(200):
        V = Q.max(1)
        V[N_CHAIN - 1] = 0.0
        for s in range(N_CHAIN - 1):
            for a in range(2):
                s2 = max(0, s - 1) if a == 0 else s + 1
                r = float(s2 == N_CHAIN - 1)
                Q[s, a] = r + (0.0 if s2 == N_CHAIN - 1 else GAMMA * V[s2])
    return Q


# ---------------------------------------------------------------------------
def test_q_net_forward_shape():
    q = make_q_net(4, 2, (64, 64))
    out = q(torch.zeros(7, 4))
    assert out.shape == (7, 2)
    assert sum(p.numel() for p in q.parameters()) == 4 * 64 + 64 + 64 * 64 + 64 + 64 * 2 + 2


def test_huber_values_and_gradient():
    d = torch.tensor([-3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0], requires_grad=True)
    h = huber(d, 1.0)
    expected = np.where(np.abs(d.detach().numpy()) <= 1, 0.5 * d.detach().numpy() ** 2,
                        np.abs(d.detach().numpy()) - 0.5)
    assert np.allclose(h.detach().numpy(), expected)
    assert np.allclose(h.detach().numpy(), [2.5, 0.5, 0.125, 0.0, 0.125, 0.5, 2.5])
    # 与 torch 内置的 smooth_l1（beta=1）一致
    assert torch.allclose(h, F.smooth_l1_loss(d, torch.zeros_like(d), reduction="none", beta=1.0))
    # 梯度 = clip(δ, -κ, κ)：大误差的样本只"推"一个固定的力
    h.sum().backward()
    assert np.allclose(d.grad.numpy(), np.clip(d.detach().numpy(), -1, 1))
    # κ=2：|δ|=3 时 2*(3-1) = 4
    assert huber(torch.tensor([3.0]), 2.0).item() == pytest.approx(4.0)


def test_td_targets_terminal_vs_truncated():
    net = torch.nn.Linear(3, 2)
    with torch.no_grad():
        net.weight.zero_()
        net.bias.copy_(torch.tensor([1.0, 3.0]))           # Q⁻(s', ·) = [1, 3]，max = 3
    rew = torch.tensor([1.0, 1.0])
    done = torch.tensor([1.0, 0.0])                         # 第 1 条终止；第 2 条未结束（或只是截断）
    y = td_targets(net, rew, torch.zeros(2, 3), done, gamma=0.9)
    assert torch.allclose(y, torch.tensor([1.0, 1.0 + 0.9 * 3.0]))
    assert not y.requires_grad                              # 目标不参与求导


def _agent(cfg, obs_dim=N_CHAIN, seed=0):
    torch.manual_seed(seed)
    return DQNAgent(obs_dim, 2, cfg, np.random.default_rng(seed))


def _chain_batch():
    """链式 MDP 所有 (s, a) 的转移，组成一个固定的 batch。"""
    obs, act, rew, nxt, done = [], [], [], [], []
    eye = np.eye(N_CHAIN, dtype=np.float32)
    for s in range(N_CHAIN - 1):
        for a in range(2):
            s2 = max(0, s - 1) if a == 0 else s + 1
            obs.append(eye[s]); act.append(a); nxt.append(eye[s2])
            rew.append(float(s2 == N_CHAIN - 1)); done.append(float(s2 == N_CHAIN - 1))
    return {"obs": np.array(obs), "act": np.array(act, dtype=np.int64), "rew": np.array(rew, dtype=np.float32),
            "next_obs": np.array(nxt), "done": np.array(done, dtype=np.float32)}


def test_target_network_frozen_between_syncs():
    cfg = DQNConfig(hidden=(16,), lr=1e-2, gamma=GAMMA, target_period=5)
    ag = _agent(cfg)
    before = [p.clone() for p in ag.q_target.parameters()]
    batch = _chain_batch()
    for _ in range(4):
        ag.update(batch)
    # 4 次更新后：在线网络变了，目标网络没变
    assert all(torch.equal(a, b) for a, b in zip(before, ag.q_target.parameters()))
    assert not all(torch.equal(a, b) for a, b in zip(before, ag.q.parameters()))
    ag.update(batch)                                        # 第 5 次：同步
    assert all(torch.equal(a, b) for a, b in zip(ag.q.parameters(), ag.q_target.parameters()))


@pytest.mark.parametrize("loss", ["mse", "huber"])
def test_dqn_updates_converge_to_q_star(loss):
    """固定 batch（全部转移）上反复做 DQN 更新 = 拟合 Q 值迭代，应收敛到 Q*，贝尔曼残差≈0。"""
    cfg = DQNConfig(hidden=(32,), lr=5e-3, gamma=GAMMA, target_period=50, loss=loss, grad_clip=0)
    ag = _agent(cfg)
    batch = _chain_batch()
    for _ in range(2500):
        ag.update(batch)
    with torch.no_grad():
        Q = ag.q(torch.eye(N_CHAIN)).numpy()
    Qs = chain_q_star()
    assert np.max(np.abs(Q[:N_CHAIN - 1] - Qs[:N_CHAIN - 1])) < 0.02
    # 贝尔曼最优方程残差：Q(s,a) - [r + γ max Q(s')]
    with torch.no_grad():
        y = td_targets(ag.q, torch.as_tensor(batch["rew"]), torch.as_tensor(batch["next_obs"]),
                       torch.as_tensor(batch["done"]), GAMMA).numpy()
        qsa = ag.q(torch.as_tensor(batch["obs"])).gather(1, torch.as_tensor(batch["act"])[:, None])[:, 0].numpy()
    assert np.max(np.abs(qsa - y)) < 0.02


def test_truncation_is_not_termination():
    """永不终止、每 5 步截断：正确实现学到 Q ≈ 1/(1-γ)=10；若把截断当终止，Q = 1 + γ·(4/5)·Q ≈ 3.57。"""
    cfg = DQNConfig(hidden=(16,), lr=3e-3, gamma=GAMMA, batch_size=32, buffer_size=1000, learning_starts=50,
                    train_freq=1, target_period=20, total_steps=1500, eval_every=1500, eval_episodes=1,
                    eps_decay_steps=1)
    log = train_dqn("AlwaysTrunc08-v0", cfg, seed=0)
    assert log["q_probe"][-1] == pytest.approx(1.0 / (1.0 - GAMMA), abs=1.0)
    assert log["eval_returns"][-1] == 5.0                   # 每个 episode 5 步、每步 1
    # 对照：同样的数据流，但第 5 步记成"终止"（= 把截断误当终止），Q 只能学到 1/(1-0.72) ≈ 3.57
    wrong = train_dqn("TermEvery508-v0", cfg, seed=0)
    assert wrong["q_probe"][-1] == pytest.approx(1.0 / (1.0 - GAMMA * 0.8), abs=0.5)


def _chain_cfg():
    return DQNConfig(hidden=(32,), lr=3e-3, gamma=GAMMA, batch_size=32, buffer_size=5000, learning_starts=200,
                     train_freq=1, target_period=50, total_steps=2000, eval_every=500, eval_episodes=2,
                     eps_decay_steps=1000)


def test_train_loop_learns_chain_and_is_reproducible():
    a = train_dqn("Chain08-v0", _chain_cfg(), seed=3)
    # 贪心策略一路向右：4 步拿到奖励 1（回报 1）
    assert a["eval_returns"][-1] == 1.0
    ag = train_dqn("Chain08-v0", _chain_cfg(), seed=3, keep_agent=True)["agent"]
    with torch.no_grad():
        Q = ag.q(torch.eye(N_CHAIN)).numpy()
    Qs = chain_q_star()
    # 最优动作（右）的 Q 值接近 γ^k
    assert np.max(np.abs(Q[:N_CHAIN - 1, 1] - Qs[:N_CHAIN - 1, 1])) < 0.1
    assert (Q[:N_CHAIN - 1].argmax(1) == 1).all()
    b = train_dqn("Chain08-v0", _chain_cfg(), seed=3)
    for k in ("eval_returns", "q_probe", "loss", "ep_returns"):
        assert np.array_equal(a[k], b[k], equal_nan=True)  # 同一 seed 逐位可复现


def test_batched_greedy_eval_matches_sequential():
    torch.manual_seed(0)
    q = make_q_net(4, 2, (16,))
    envs = [make_env("CartPole-v1") for _ in range(3)]
    seq = evaluate(lambda o: int(q(torch.as_tensor(o)[None]).argmax(1).item()), make_env("CartPole-v1"), 3)
    assert evaluate_greedy(q, envs) == pytest.approx(seq)


def test_eps_schedules():
    lin = make_eps_fn(DQNConfig(eps_start=1.0, eps_end=0.05, eps_decay_steps=1000))
    assert lin(0) == 1.0 and lin(500) == pytest.approx(0.525) and lin(1000) == pytest.approx(0.05)
    assert lin(10 ** 6) == pytest.approx(0.05)
    ex = make_eps_fn(DQNConfig(eps_start=1.0, eps_end=0.05, eps_decay_steps=1000, eps_schedule="exp"))
    assert ex(1000) == pytest.approx(0.05 + 0.95 * np.exp(-1))
