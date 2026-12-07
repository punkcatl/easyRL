"""09 课测试：求和树、优先采样与重要性权重、n 步回报、Double 目标、Dueling 可辨识性、最大化偏差、小环境学习。"""
import numpy as np
import pytest
import torch

from rlcourse.algos.dqn_ext import (DQNConfig, DuelingQNet, NStepAccumulator, NStepReplay, SumTree,
                                    combo_name, make_qnet, td_target, train_dqn)
from rlcourse.algos.dqn_ext_bias import (expected_max_std_normal, max_estimator_bias,
                                         maximization_bias_mdp)


# ---------------------------------------------------------------- 求和树
def test_sumtree_total_and_find_match_cumsum():
    rng = np.random.default_rng(0)
    p = rng.random(37) * 5
    tree = SumTree(37)
    tree.update(np.arange(37), p)
    assert tree.total == pytest.approx(p.sum())
    u = rng.random(2000) * p.sum()
    expected = np.searchsorted(np.cumsum(p), u, side="right")   # 前缀和 > u 的第一个下标
    assert np.array_equal(tree.find(u), expected)
    # 改一个叶子后总和与查找同步更新
    tree.update([5], [100.0])
    p[5] = 100.0
    assert tree.total == pytest.approx(p.sum())
    u = rng.random(2000) * p.sum()
    assert np.array_equal(tree.find(u), np.searchsorted(np.cumsum(p), u, side="right"))


def test_per_sampling_frequency_proportional_to_priority():
    """α=1 时，被抽中的频率应 ∝ |δ|+ε：卡方检验。"""
    rng = np.random.default_rng(1)
    buf = NStepReplay(16, 2, per=True, alpha=1.0, eps=0.0)
    for i in range(10):
        buf.add(np.zeros(2), 0, 0.0, np.zeros(2), 0.0, 0.99)
    td = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], float)
    buf.update_priorities(np.arange(10), td)
    counts = np.zeros(10)
    for _ in range(400):
        b = buf.sample(64, rng, beta=1.0)
        counts += np.bincount(b["idx"], minlength=10)
    expected = td / td.sum() * counts.sum()
    chi2 = ((counts - expected) ** 2 / expected).sum()
    assert chi2 < 27.9      # 9 个自由度，p = 0.001 的临界值


def test_per_importance_weights_make_estimate_unbiased():
    """β=1 时 E_PER[w·f] / E[w] 的修正：Σ P(i)·(1/(N P(i)))·f(i) = 均匀平均。用权重加权的样本均值 ≈ 均匀均值。"""
    rng = np.random.default_rng(2)
    N = 50
    buf = NStepReplay(64, 1, per=True, alpha=0.8, eps=1e-3)
    f = rng.normal(size=N)
    for i in range(N):
        buf.add(np.zeros(1), 0, f[i], np.zeros(1), 0.0, 0.99)
    buf.update_priorities(np.arange(N), rng.exponential(size=N) * 3)
    est = []
    for _ in range(300):
        b = buf.sample(256, rng, beta=1.0)
        P = buf.tree.leaves(N)[b["idx"]] / buf.tree.total
        w_raw = 1.0 / (N * P)                         # 未归一化的 IS 权重
        assert np.allclose(b["w"] / b["w"].max(), w_raw / w_raw.max(), rtol=1e-4)
        est.append(np.mean(w_raw * b["rew"]))
    assert abs(np.mean(est) - f.mean()) < 0.05
    # 不加修正（直接平均）是有偏的：偏向高优先级样本
    b = buf.sample(20000, rng, beta=1.0)
    biased = b["rew"].mean()
    pri = buf.tree.leaves(N)
    assert biased == pytest.approx((pri / pri.sum() * f).sum(), abs=0.05)
    assert b["w"].max() <= 1.0 + 1e-6


# ---------------------------------------------------------------- n 步
def test_nstep_accumulator_returns_and_discounts():
    g = 0.9
    acc = NStepAccumulator(3, g)
    out = []
    for t in range(5):
        term = t == 4
        out += acc.push(t, 0, float(t + 1), t + 1, term, False)
    # 正常凑满 3 步：s0 → R = 1 + 0.9·2 + 0.81·3，下一个状态 s3，disc = 0.9^3
    s0 = out[0]
    assert s0[0] == 0 and s0[3] == 3
    assert s0[2] == pytest.approx(1 + 0.9 * 2 + 0.81 * 3)
    assert s0[5] == pytest.approx(0.9 ** 3) and s0[4] == 0.0
    # 终止时吐出剩下的：s2(3 步) s3(2 步) s4(1 步)，都 done=1
    assert [o[0] for o in out] == [0, 1, 2, 3, 4]
    assert out[-1][2] == pytest.approx(5.0) and out[-1][4] == 1.0
    assert out[-2][2] == pytest.approx(4 + 0.9 * 5) and out[-2][5] == pytest.approx(0.81)


def test_nstep_truncation_keeps_bootstrap():
    acc = NStepAccumulator(3, 0.5)
    acc.push(0, 0, 1.0, 1, False, False)
    out = acc.push(1, 0, 1.0, 2, False, True)          # 时间到（截断）
    assert len(out) == 2
    assert all(o[4] == 0.0 for o in out)               # 截断不是终止：仍然 bootstrap
    assert out[0][2] == pytest.approx(1.5) and out[0][5] == pytest.approx(0.25)
    assert out[1][2] == pytest.approx(1.0) and out[1][5] == pytest.approx(0.5)


def test_nstep_one_equals_plain_transition():
    acc = NStepAccumulator(1, 0.99)
    (o,) = acc.push("s", 1, 2.0, "s2", False, False)
    assert o == ("s", 1, 2.0, "s2", 0.0, 0.99)


# ---------------------------------------------------------------- Double 目标
class _Table(torch.nn.Module):
    def __init__(self, values):
        super().__init__()
        self.v = torch.tensor(values, dtype=torch.float32)

    def forward(self, x):
        return self.v[x.long().squeeze(1)]


def test_double_target_uses_online_argmax_target_value():
    q_online = _Table([[3.0, 2.0], [0.0, 1.0]])
    q_target = _Table([[1.0, 5.0], [4.0, 2.0]])
    batch = {"next_obs": torch.tensor([[0.0], [1.0]]), "rew": torch.tensor([1.0, 0.0]),
             "disc": torch.tensor([0.5, 0.5]), "done": torch.tensor([0.0, 1.0])}
    y_dqn = td_target(q_online, q_target, batch, double=False)
    y_ddqn = td_target(q_online, q_target, batch, double=True)
    assert torch.allclose(y_dqn, torch.tensor([1 + 0.5 * 5, 0.0]))     # max 目标网络 = 5；终止的不 bootstrap
    assert torch.allclose(y_ddqn, torch.tensor([1 + 0.5 * 1, 0.0]))    # 在线选 a=0，目标网络评 = 1
    assert torch.all(y_ddqn <= y_dqn)                                   # Double 目标永远 ≤ max 目标


# ---------------------------------------------------------------- Dueling
def test_dueling_identifiability_and_shapes():
    torch.manual_seed(0)
    net = DuelingQNet(4, 3, hidden=16)
    x = torch.randn(7, 4)
    q, v, a = net(x, return_parts=True)
    assert q.shape == (7, 3) and v.shape == (7, 1) and a.shape == (7, 3)
    assert torch.allclose((q - v).mean(dim=1), torch.zeros(7), atol=1e-6)   # 平均优势为 0 → V = mean_a Q
    assert torch.allclose(v.squeeze(1), q.mean(dim=1), atol=1e-6)
    # 给 A 头所有输出加同一个常数，Q 不变（减均值把这个自由度消掉了）
    with torch.no_grad():
        net.a[-1].bias += 10.0
    assert torch.allclose(net(x), q, atol=1e-5)
    assert make_qnet(4, 2, 32, dueling=False)(x).shape == (7, 2)


# ---------------------------------------------------------------- 最大化偏差
def test_max_estimator_bias_matches_theory_and_double_is_unbiased():
    rng = np.random.default_rng(3)
    K, sigma, n = 5, 1.0, 10
    single, double = max_estimator_bias(K, sigma, n, 40000, rng)
    theory = sigma / np.sqrt(n) * expected_max_std_normal(K)     # 样本均值 ~ N(0, σ²/n)
    se = single.std() / np.sqrt(len(single))
    assert abs(single.mean() - theory) < 4 * se
    assert single.mean() > 0.3                                   # 明显过估计
    assert abs(double.mean()) < 4 * double.std() / np.sqrt(len(double))   # 双估计器无偏
    assert expected_max_std_normal(2) == pytest.approx(1 / np.sqrt(np.pi), abs=1e-4)
    assert expected_max_std_normal(1) == pytest.approx(0.0, abs=1e-6)


def test_maximization_bias_mdp_q_learning_vs_double():
    q = maximization_bias_mdp(n_b_actions=10, episodes=300, runs=1000, double=False, seed=0)
    d = maximization_bias_mdp(n_b_actions=10, episodes=300, runs=1000, double=True, seed=0)
    assert q["left_frac"][:30].mean() > 0.25                     # Q-learning 早期被骗去"左"
    assert q["left_frac"][:30].mean() > 2 * d["left_frac"][:30].mean()
    assert abs(d["left_frac"][-100:].mean() - 0.05) < 0.03       # Double 接近最优 ε/2 = 5%
    one = maximization_bias_mdp(n_b_actions=1, episodes=300, runs=1000, double=False, seed=0)
    assert one["left_frac"][:30].mean() < 0.4                    # 只有 1 个动作时没有 max，偏差小得多


# ---------------------------------------------------------------- 小环境能学会
def test_dqn_learns_cartpole_quickly():
    torch.set_num_threads(1)
    cfg = DQNConfig.for_env("CartPole-v1", total_steps=4000, eval_every=4000, eval_episodes=2,
                            double=True, n_step=3)
    out = train_dqn(cfg, seed=0)
    print("eval returns", out["eval_return"])
    assert out["eval_return"][-1] > 150                  # 4000 步后能撑过 150 步（随机策略约 20 步）
    assert out["eval_return"][-1] > out["eval_return"][0] + 50
    assert combo_name(True, False, False, 3) == "Double+3-step"
