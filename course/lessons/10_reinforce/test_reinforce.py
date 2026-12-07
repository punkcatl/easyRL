"""10 课测试：对数概率梯度、策略梯度估计的无偏性、基线的方差性质、REINFORCE 能学会。"""
import numpy as np
import pytest

from rlcourse.algos import reinforce as R
from rlcourse.common import make_rng, set_torch_threads

set_torch_threads(1)


# ---------------------------------------------------------------------------
# 回报与对数概率梯度
# ---------------------------------------------------------------------------
def test_reward_to_go_matches_definition():
    r = np.array([1.0, -2.0, 0.5, 3.0])
    g = 0.9
    expect = [sum(g ** (k - t) * r[k] for k in range(t, 4)) for t in range(4)]
    assert np.allclose(R.reward_to_go(r, g), expect)
    assert np.allclose(R.reward_to_go(np.ones(5), 1.0), [5, 4, 3, 2, 1])


def test_softmax_logprob_grad_matches_autograd_and_score_identity():
    torch = pytest.importorskip("torch")
    rng = make_rng(0)
    for _ in range(5):
        h = rng.normal(size=4) * 2
        pi = R.softmax(h)
        for a in range(4):
            ht = torch.tensor(h, requires_grad=True)
            torch.log_softmax(ht, -1)[a].backward()
            assert np.allclose(R.softmax_logprob_grad(h, a), ht.grad.numpy(), atol=1e-10)
        # 得分函数的期望为 0：Σ_a π(a) ∇log π(a) = 0（精确）
        mean_score = sum(pi[a] * R.softmax_logprob_grad(h, a) for a in range(4))
        assert np.allclose(mean_score, 0.0, atol=1e-12)


def test_gaussian_logprob_and_grad():
    torch = pytest.importorskip("torch")
    # log π 与 torch.distributions.Normal 一致，梯度与 autograd 一致
    for a, mu, ls in [(0.3, -0.2, 0.1), (2.0, 1.0, -0.7), (-1.5, 0.4, 0.9)]:
        mu_t = torch.tensor(mu, dtype=torch.float64, requires_grad=True)
        ls_t = torch.tensor(ls, dtype=torch.float64, requires_grad=True)
        lp = torch.distributions.Normal(mu_t, ls_t.exp()).log_prob(torch.tensor(a, dtype=torch.float64))
        lp.backward()
        assert np.isclose(R.gaussian_logprob(a, mu, ls), lp.item())
        gmu, gls = R.gaussian_logprob_grad(a, mu, ls)
        assert np.isclose(gmu, mu_t.grad.item()) and np.isclose(gls, ls_t.grad.item())
    # E[∇log π] = 0（蒙特卡洛，误差 < 4 个标准误）
    rng = make_rng(1)
    a = rng.normal(0.5, 2.0, size=200_000)
    gmu, gls = R.gaussian_logprob_grad(a, 0.5, np.log(2.0))
    for g in (gmu, gls):
        assert abs(g.mean()) < 4 * g.std() / np.sqrt(len(g))


# ---------------------------------------------------------------------------
# 短走廊：解析价值、梯度估计无偏、REINFORCE 收敛到最优随机策略
# ---------------------------------------------------------------------------
def test_corridor_value_and_optimum():
    # S&B 例 13.1：最优 p* = 2 − √2 ≈ 0.586，J* = −(6 + 4√2) ≈ −11.66；ε-greedy(0.1) 只有 −44 / −82
    p, j = R.corridor_optimal()
    assert abs(p - (2 - np.sqrt(2))) < 1e-4
    assert abs(j - (-11.6568)) < 1e-3
    eg = R.corridor_eps_greedy_values(0.1)
    assert eg["right"] < -40 and eg["left"] < -80
    # 解析值与蒙特卡洛模拟一致
    rng = make_rng(3)
    lens = []
    for _ in range(4000):
        s, T = 0, 0
        while True:
            s, _, done = R.corridor_step(s, int(rng.random() < 0.5))
            T += 1
            if done:
                break
        lens.append(T)
    lens = np.array(lens)
    assert abs(-lens.mean() - R.corridor_value(0.5)) < 4 * lens.std() / np.sqrt(len(lens))


@pytest.mark.parametrize("kind,b", [("full", 0.0), ("rtg", 0.0), ("base", -10.0)])
def test_corridor_policy_gradient_unbiased(kind, b):
    """三种估计量的均值都等于真梯度（链式法则 + 中心差分），z 检验 |z| < 4。"""
    p = 0.3
    g = R.corridor_pg_samples(p, 6000, make_rng(11), kind=kind, b=b)
    true = R.corridor_true_grad(p)
    z = (g.mean() - true) / (g.std(ddof=1) / np.sqrt(len(g)))
    assert abs(z) < 4, (g.mean(), true)


def test_corridor_baseline_and_causality_reduce_variance():
    p = 0.3
    v_full = R.corridor_pg_samples(p, 3000, make_rng(5), kind="full").var()
    v_rtg = R.corridor_pg_samples(p, 3000, make_rng(5), kind="rtg").var()
    v_base = R.corridor_pg_samples(p, 3000, make_rng(5), kind="base", b=R.corridor_value(p)).var()
    assert v_rtg < v_full and v_base < v_rtg


def test_corridor_reinforce_learns_optimal_stochastic_policy():
    p_star, j_star = R.corridor_optimal()
    finals, rets = [], []
    for s in range(6):
        r, pr = R.corridor_reinforce(2 ** -9, 600, s, alpha_w=2 ** -6)
        finals.append(pr[-1])
        rets.append(r[-100:].mean())
    assert abs(np.mean(finals) - p_star) < 0.12
    assert np.mean(rets) > j_star - 4          # 接近 −11.7（初始策略约 −80）


# ---------------------------------------------------------------------------
# 一维高斯：基线不改变期望，只改变方差；解析方差与最优基线
# ---------------------------------------------------------------------------
def test_gauss_toy_baseline_unbiased_and_variance_formula():
    toy = R.GaussToy(mu=0.0, log_std=0.0, a_star=1.0, R0=10.0)
    true = toy.true_grad_mu()
    for b in (0.0, 6.0, 15.0):
        g = toy.score_estimates(200_000, b, make_rng(int(b) + 1))
        se = g.std(ddof=1) / np.sqrt(len(g))
        assert abs(g.mean() - true) < 4 * se
        assert abs(g.var() / toy.variance_of_estimate(b) - 1) < 0.05
    # 最优常数基线确实让解析方差最小
    bs = np.linspace(-20, 30, 501)
    v = [toy.variance_of_estimate(b) for b in bs]
    assert abs(bs[int(np.argmin(v))] - toy.optimal_baseline()) < 0.11
    assert toy.variance_of_estimate(toy.optimal_baseline()) < toy.variance_of_estimate(0.0) / 3


def test_gauss_reinforce_with_baseline_converges():
    toy = R.GaussToy(mu=-1.0, log_std=0.0, a_star=1.0, R0=10.0)
    mus = [R.gauss_toy_reinforce(toy, 0.01, 300, s, baseline=True)[0][-1] for s in range(5)]
    assert np.all(np.abs(np.array(mus) - 1.0) < 0.1)
    # 无基线、R0 很大时同样步长很不稳定：最终 μ 的离散程度大得多
    big = R.GaussToy(mu=-1.0, log_std=0.0, a_star=1.0, R0=30.0)
    mus_nb = [R.gauss_toy_reinforce(big, 0.01, 300, s, baseline=False)[0][-1] for s in range(5)]
    mus_b = [R.gauss_toy_reinforce(big, 0.01, 300, s, baseline=True)[0][-1] for s in range(5)]
    assert np.std(mus_nb) > 5 * np.std(mus_b)


# ---------------------------------------------------------------------------
# 网络版：权重 Ψ、梯度公式、CartPole 能学会、可复现
# ---------------------------------------------------------------------------
def test_policy_weights():
    G = np.array([10.0, 8.0, 3.0, 1.0])
    assert np.allclose(R.policy_weights(G, "none"), G)
    w = R.policy_weights(G, "normalize")
    assert abs(w.mean()) < 1e-9 and abs(w.std() - 1) < 1e-6
    assert np.allclose(R.policy_weights(G, "value", values=np.array([9.0, 8.0, 4.0, 0.0])), [1, 0, -1, 1])
    with pytest.raises(ValueError):
        R.policy_weights(G, "bogus")


def test_episode_gradient_last_layer_matches_formula():
    """最后一层权重的梯度 = Σ_t Ψ_t (onehot(A_t) − π_t) h_tᵀ（式中 h_t 是最后隐藏层输出）。"""
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    net = R.make_policy(4, 2, hidden=(8,))
    with torch.no_grad():                                  # 让输出层不再接近 0，测试更有区分度
        net[-1].weight.normal_()
    rng = make_rng(0)
    O = rng.normal(size=(6, 4)).astype(np.float32)
    A = rng.integers(0, 2, size=6)
    psi = rng.normal(size=6)
    g = R.episode_gradients(net, O, A, {"w": psi})["w"]
    params = R._np_params(net)
    hid = np.tanh(O.astype(np.float64) @ params[0].T + params[1])
    logits = hid @ params[2].T + params[3]
    pi = np.array([R.softmax(z) for z in logits])
    onehot = np.eye(2)[A]
    dW = ((psi[:, None] * (onehot - pi)).T @ hid)
    db = (psi[:, None] * (onehot - pi)).sum(0)
    n0 = params[0].size + params[1].size
    assert np.allclose(g[n0:n0 + dW.size], dW.ravel(), atol=1e-4)
    assert np.allclose(g[n0 + dW.size:], db, atol=1e-4)
    # numpy 前向与 torch 前向一致（采样用的是 numpy）
    with torch.no_grad():
        assert np.allclose(R._np_logits(params, O.astype(np.float64)), net(torch.as_tensor(O)).numpy(), atol=1e-5)


def test_cartpole_reinforce_learns_and_is_reproducible():
    cfg = R.ReinforceConfig(lr=1e-2, baseline="normalize", batch_episodes=4, total_steps=12_000)
    a = R.train_reinforce(cfg, seed=0)
    b = R.train_reinforce(cfg, seed=0)
    assert np.array_equal(a["ep_returns"], b["ep_returns"])
    r = a["ep_returns"]
    assert r[:20].mean() < 40                        # 初始接近随机策略（约 22）
    assert r[-20:].mean() > 2.5 * r[:20].mean()      # 明显变好
    assert a["entropy"][-1] < a["entropy"][0]        # 策略变得更确定


def test_gradient_variance_measurement_small():
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    net = R.make_policy(4, 2)
    params = R._np_params(net)
    out = R.measure_gradient_variance(params, seed=0, n_fit=50, n_ref=200, n_eval=150, batch_sizes=(1, 16))
    est = out["est"]
    assert set(est) == set(R.ESTIMATORS)
    # 只用"这一步之后"的回报（因果性）总是比乘整条回报的方差小
    assert est["rtg"]["tr_var"] < est["full"]["tr_var"]
    for k in R.ESTIMATORS:
        assert est[k]["proj"].shape == (150, 2)
        assert est[k]["cos_mean"][1] > est[k]["cos_mean"][0]      # 平均越多，方向越准


def test_snapshot_at_step_zero_is_initial_policy():
    """snapshot_steps 含 0 时，保存的是训练前的初始参数（不能被第一次更新覆盖）。"""
    pytest.importorskip("torch")
    from rlcourse.common import set_global_seed
    cfg = R.ReinforceConfig(lr=1e-2, baseline="none", batch_episodes=2, total_steps=300, snapshot_steps=(0, 100))
    log = R.train_reinforce(cfg, seed=3)
    set_global_seed(3)
    init = R._np_params(R.make_policy(4, 2, cfg.hidden))
    assert all(np.array_equal(a, b) for a, b in zip(log["snapshots"][0], init))
    assert not all(np.array_equal(a, b) for a, b in zip(log["snapshots"][100], init))
