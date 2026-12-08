"""第 16 课测试：误差复合公式、环境与专家、摄像头栅格、BC 回归、DAgger 数据聚合、CQL 损失与不动点、离线 Q 学习。"""
import numpy as np
import pytest

from rlcourse.algos import imitation_offline as IO
from rlcourse.algos.imitation_offline_env import (LaneParams, LQRExpert, RASTER_X, RASTER_Y, eval_set,
                                                  lane_raster, lane_step, lqr_gain, observe, rollout)

P = LaneParams()


# ---------------------------------------------------------------- 走钢丝：O(T²) vs O(T)
def test_tightrope_formula_matches_monte_carlo_and_quadratic_growth():
    eps, T = 0.01, 60
    bc, dag = IO.tightrope_expected_cost(eps, T)
    sim = IO.tightrope_simulate(eps, T, 20000, np.random.default_rng(0))[:, -1]
    # 蒙特卡洛均值与解析式相差不超过 4 个标准误
    assert abs(sim.mean() - bc[-1]) < 4 * sim.std() / np.sqrt(len(sim))
    # εT 小时 BC ≈ εT²/2；DAgger = εT
    assert bc[-1] == pytest.approx(eps * T * T / 2, rel=0.25)
    assert dag[-1] == pytest.approx(eps * T)
    # 时域翻倍：BC 约 ×4，DAgger 正好 ×2（取小 ε 保证还在二次区）
    b1, d1 = IO.tightrope_expected_cost(1e-4, 50)
    b2, d2 = IO.tightrope_expected_cost(1e-4, 100)
    assert b2[-1] / b1[-1] == pytest.approx(4.0, rel=0.05)
    assert d2[-1] / d1[-1] == pytest.approx(2.0)


# ---------------------------------------------------------------- 环境与专家
def test_lqr_gain_solves_riccati_and_stabilizes():
    K = lqr_gain(P)
    A = np.array([[1.0, P.dt * P.v], [0.0, 1.0]])
    B = np.array([[0.0], [P.dt * P.v / P.wheelbase]])
    Acl = A - B @ K[None, :]
    eig = np.linalg.eigvals(Acl)
    assert np.all(np.abs(eig) < 1.0)
    Q, R = np.diag([P.q_y, P.q_psi]), P.r_u
    # 用闭环代价矩阵 Pc = Σ_k (Acl^T)^k (Q + K^T R K) Acl^k（不经过 scipy）验证离散 Riccati 方程与增益公式
    Pc, M = np.zeros((2, 2)), np.eye(2)
    for _ in range(5000):
        Pc += M.T @ (Q + R * np.outer(K, K)) @ M
        M = Acl @ M
    S = R + float(B.T @ Pc @ B)
    riccati = Q + A.T @ Pc @ A - (A.T @ Pc @ B) @ (B.T @ Pc @ A) / S
    assert np.allclose(riccati, Pc, rtol=1e-6, atol=1e-8)
    assert np.allclose(K, (B.T @ Pc @ A).ravel() / S, rtol=1e-6)
    # LQR 增益是代价最小的：小幅改动增益后，同一初值的二次代价只会变大

    def cost(Kx):
        x, c = np.array([0.5, 0.05]), 0.0
        for _ in range(2000):
            u = -Kx @ x
            c += x @ Q @ x + R * u * u
            x = A @ x + B[:, 0] * u
        return c
    c0 = cost(K)
    for d in ([0.05, 0], [-0.05, 0], [0, 0.1], [0, -0.1]):
        assert cost(K + np.array(d)) > c0


def test_dynamics_straight_road_and_steady_curve():
    # 直路、零误差、零转角：保持不动
    ey, epsi, r, off = lane_step(np.array([0.0]), np.array([0.0]), np.array([0.0]), np.array([0.0]), P)
    assert ey[0] == 0 and epsi[0] == 0 and r[0] == pytest.approx(1.0) and not off[0]
    # 定曲率弯道上，前馈转角 atan(Lκ) 让航向误差不变
    kappa = 0.02
    a = np.arctan(P.wheelbase * kappa) / P.delta_max
    _, epsi2, _, _ = lane_step(np.array([0.0]), np.array([0.0]), np.array([a]), np.array([kappa]), P)
    assert abs(epsi2[0]) < 1e-12


def test_expert_keeps_lane_and_rollout_bookkeeping():
    roads, ey0, epsi0 = eval_set(12, 5, P)
    o = rollout(LQRExpert(P), roads, ey0, epsi0, P)
    assert not o["offroad"].any()
    assert np.abs(o["ey"]).max() < 0.3
    assert len(o["obs"]) == 12 * P.horizon            # 全程在路上：每条道路 horizon 步
    assert np.all(o["rew"] <= 1.0)
    # 一个必然驶出的策略：驶出后偏离曲线停在边界、不再记录数据
    o2 = rollout(lambda obs: np.ones(len(obs)), roads, ey0, epsi0, P)
    assert o2["offroad"].all()
    assert np.allclose(np.abs(o2["ey"][:, -1]), P.half_width)
    assert len(o2["obs"]) == o2["alive"][:, :-1].sum()
    assert np.all(o2["term"].sum() == 12)


def test_lane_raster_shows_lines_at_right_columns():
    obs = observe(np.array([0.0, 0.5]), np.array([0.0, 0.0]), np.array([0.0, 0.0]), P)
    img = lane_raster(obs, P).reshape(2, len(RASTER_X), len(RASTER_Y))
    row0 = img[0, 0]
    peaks = np.sort(RASTER_Y[np.argsort(row0)[-2:]])
    assert np.allclose(peaks, [-1.75, 1.75], atol=0.13)
    # 车往左偏 0.5 m，车道线在车辆坐标系里往右移 0.5 m
    peaks2 = np.sort(RASTER_Y[np.argsort(img[1, 0])[-2:]])
    assert np.allclose(peaks2, [-2.25, 1.25], atol=0.13)


# ---------------------------------------------------------------- BC / DAgger
def test_bc_fit_recovers_linear_expert_on_state_features():
    import torch
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    cfg = IO.ILConfig(features="state", steps_first=1500)
    X = rng.uniform(-1, 1, (2000, 3)).astype(np.float32)
    expert = LQRExpert(P)
    Y = expert(X)
    net = IO.make_policy_net(cfg)
    _, losses = IO.bc_fit(net, X, Y, cfg.steps_first, cfg, rng)
    assert losses[-100:].mean() < 1e-3 < losses[:10].mean()
    Xt = rng.uniform(-1, 1, (500, 3)).astype(np.float32)
    pred = IO.torch_policy(net, cfg)(Xt)
    assert np.abs(pred - expert(Xt)).mean() < 0.03


def test_dagger_aggregates_data_and_starts_from_bc():
    cfg = IO.ILConfig(features="state", steps_first=150, steps_iter=60, hidden=(16,))
    hist = IO.train_dagger(3, 0.0, 0, cfg, P, n_eval=4)
    bc1 = IO.train_bc(1, 0.0, 0, cfg, P, n_eval=4)
    assert len(hist) == 3
    assert hist[0]["n_samples"] == bc1["n_samples"] == P.horizon
    assert hist[0]["ret"] == pytest.approx(bc1["ret"])        # 第 1 轮 DAgger 就是同 seed 的 BC
    ns = [h["n_samples"] for h in hist]
    assert ns[0] < ns[1] < ns[2]                               # 每轮都并入新数据


def test_collect_demos_labels_are_clean_expert_actions():
    obs, act = IO.collect_demos(2, 0.2, 0, P)
    assert np.allclose(act, LQRExpert(P)(obs))


# ---------------------------------------------------------------- CQL
def test_cql_loss_values_match_hand_computation():
    import torch
    q_tab = torch.tensor([[1.0, 2.0, 0.5], [0.0, -1.0, 3.0]])
    q_next = torch.tensor([[0.2, 0.4, 0.1], [5.0, 1.0, 2.0]])
    batch = {"obs": torch.zeros(2, 1), "obs2": torch.ones(2, 1), "act": torch.tensor([0, 2]),
             "rew": torch.tensor([1.0, -1.0]), "term": torch.tensor([0.0, 1.0])}
    qn = lambda x: q_tab if float(x.sum()) == 0 else q_next          # noqa: E731
    total, td, cql = IO.cql_dqn_loss(qn, qn, batch, 0.9, 2.0)
    y = np.array([1 + 0.9 * 0.4, -1.0])
    q_sa = np.array([1.0, 3.0])
    td_ref = 0.5 * np.mean((q_sa - y) ** 2)
    lse = np.log(np.exp([1, 2, 0.5]).sum()), np.log(np.exp([0, -1, 3]).sum())
    cql_ref = np.mean(np.array(lse) - q_sa)
    assert float(td) == pytest.approx(td_ref, rel=1e-6)
    assert float(cql) == pytest.approx(cql_ref, rel=1e-6)
    assert float(total) == pytest.approx(td_ref + 2.0 * cql_ref, rel=1e-6)
    assert float(cql) > 0
    total0, td0, _ = IO.cql_dqn_loss(qn, qn, batch, 0.9, 0.0)    # α = 0：总损失就是普通 TD 损失
    assert float(total0) == pytest.approx(float(td0), rel=1e-6)
    assert float(total0) == pytest.approx(td_ref, rel=1e-6)


def test_cql_gradient_pushes_down_unseen_and_up_data_action():
    import torch
    q = torch.tensor([[1.0, 2.0, 0.5]], requires_grad=True)
    cql = torch.logsumexp(q, 1) - q[:, 0]
    cql.sum().backward()
    sm = torch.softmax(q.detach(), 1)[0]
    g = q.grad[0]
    assert g[0] == pytest.approx(float(sm[0] - 1))      # 数据动作：梯度 < 0 → 下降方向会抬高它
    assert g[1] == pytest.approx(float(sm[1])) and g[1] > 0
    assert float(g.sum()) == pytest.approx(0.0, abs=1e-6)   # 整体平移不改变 CQL 项


def test_tabular_cql_fixed_point_matches_gradient_descent():
    r = np.array([1.0, 0.5, -0.2, 0.8])
    pi_b = np.array([0.6, 0.3, 0.05, 0.05])
    mu = np.exp(r) / np.exp(r).sum()
    for alpha in (0.0, 0.1, 0.5):
        Q = IO.cql_tabular_solve(r, pi_b, mu, alpha)
        assert np.allclose(Q, IO.cql_tabular_fixed_point(r, pi_b, mu, alpha), atol=1e-6)
        # 在 μ 下的期望价值被低估：E_μ[Q] - E_μ[r] = -α (Σ μ²/π_β - 1) ≤ 0
        gap = mu @ Q - mu @ r
        assert gap == pytest.approx(-alpha * ((mu ** 2 / pi_b).sum() - 1), abs=1e-6)
        assert gap <= 1e-9


def test_toy_extrapolation_error_and_cql_fix():
    g = np.linspace(-1, 1, 81)
    rng = np.random.default_rng(0)
    da = np.clip(-0.2 + 0.1 * rng.standard_normal(20), -1, 1)
    dr = IO.toy_true_q(da) + 0.1 * rng.standard_normal(20)
    over0, over1, out0 = [], [], []
    for k in range(4):
        q0 = IO.toy_fit_q(da, dr, g, 0.0, np.random.default_rng(100 + k), steps=1500)
        q1 = IO.toy_fit_q(da, dr, g, 0.5, np.random.default_rng(100 + k), steps=1500)
        i0, i1 = q0.argmax(), q1.argmax()
        over0.append(q0[i0] - IO.toy_true_q(g[i0:i0 + 1])[0])
        over1.append(q1[i1] - IO.toy_true_q(g[i1:i1 + 1])[0])
        out0.append(abs(g[i0] - da.mean()) > 0.4)
    assert np.mean(over0) > 1.0                 # 不加约束：max 专挑没数据处的高估
    assert np.mean(out0) >= 0.5
    assert np.mean(over1) < 0.5 * np.mean(over0)


def test_offline_q_learning_fits_terminal_rewards_and_cql_lowers_unseen():
    import torch

    from rlcourse.common.nets import mlp
    rng = np.random.default_rng(0)
    N = 512
    obs = rng.uniform(-1, 1, (N, 3)).astype(np.float32)
    data = {"obs": obs, "obs2": obs, "act": np.full(N, 3), "rew": np.ones(N, np.float32),
            "term": np.ones(N, np.float32)}
    # train_offline 能跑通、日志形状正确
    log = IO.train_offline(data, IO.OfflineConfig(steps=200, eval_every=100, n_eval=2, hidden=(16,)), 0,
                           LaneParams(horizon=20))
    assert log["q_est"].shape == (2,) and log["ret"].shape == (2,)
    # 终止转移的目标就是 r = 1：普通 DQN 把数据动作的 Q 学到 1；
    # CQL 的不动点 Q(a_data) = 1 + α(1 - μ(a_data)) ≥ 1，并把没见过的动作压到它下面
    for alpha in (0.0, 1.0):
        torch.manual_seed(0)
        q = mlp(3, len(IO.ACTIONS), hidden=(32, 32))
        opt = torch.optim.Adam(q.parameters(), lr=3e-3)
        D = {k: torch.as_tensor(v) for k, v in data.items()}
        for _ in range(600):
            loss, _, _ = IO.cql_dqn_loss(q, q, D, 0.95, alpha)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            qa = q(D["obs"])
        others = torch.cat([qa[:, :3], qa[:, 4:]], 1)
        if alpha == 0:
            assert float(qa[:, 3].mean()) == pytest.approx(1.0, abs=0.05)
        else:
            mu_data = torch.softmax(qa, 1)[:, 3]
            assert float((qa[:, 3] - (1 + alpha * (1 - mu_data))).abs().mean()) < 0.1
            assert float((qa[:, 3:4] - others).min()) > 0.5
