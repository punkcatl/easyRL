"""13 课测试：确定性策略梯度定理、TD 目标（双 Q 取小 / 目标平滑 / 终止）、延迟更新与软更新、
过估计与平滑玩具的统计性质、车道保持环境与 LQR 基线、小问题上演员-评论家能学会。"""
import copy

import numpy as np
import pytest
import torch

from rlcourse.algos.ddpg_td3 import (Agent, TD3Config, discounted_returns, make_actor, make_critic,
                                     td_target, train, with_tricks)
from rlcourse.algos.ddpg_td3_env import (LaneKeepEnv, LaneKeepParams, eval_roads, lane_reward, lane_step,
                                         lqr_policy, make_road, rollout)
from rlcourse.algos.ddpg_td3_theory import (A_GRID, ScalarLQ, overestimation_toy, propagation_time_constant,
                                            smoothed, soft_target_value, spiky_critic, true_q)


# ---------------------------------------------------------------- 确定性策略梯度定理
@pytest.mark.parametrize("gamma", [0.5, 0.9, 0.99])
@pytest.mark.parametrize("k", [0.2, 0.6, 1.3])
def test_dpg_theorem_matches_true_gradient(gamma, k):
    """Σ_t γ^t ∂μ/∂k ∂Q/∂a 等于 J(k) 的解析导数和有限差分。"""
    m = ScalarLQ(A=1.0, B=0.5, q=1.0, rho=0.5, gamma=gamma)
    assert m.stable(k)
    g_dpg = m.dJ_dpg(k, s0=1.3, T=5000)
    assert g_dpg == pytest.approx(m.dJ_analytic(k, s0=1.3), rel=1e-6, abs=1e-9)
    assert g_dpg == pytest.approx(m.dJ_finite_diff(k, s0=1.3), rel=1e-5, abs=1e-6)


def test_dpg_gradient_vanishes_at_lqr_optimum():
    m = ScalarLQ(gamma=0.9)
    k_star = m.optimal_k()
    assert abs(m.dJ_dpg(k_star)) < 1e-9
    ks = np.linspace(0.05, 1.6, 300)
    assert ks[np.argmax([m.J(k) for k in ks])] == pytest.approx(k_star, abs=0.01)


def test_q_function_satisfies_bellman_equation():
    """Q^μ(s,a) = r + γ Q^μ(s', μ(s'))。"""
    m = ScalarLQ(gamma=0.8)
    k, s, a = 0.7, 0.9, -0.3
    s2 = m.A * s + m.B * a
    lhs = m.Q(s, a, k)
    rhs = -(m.q * s ** 2 + m.rho * a ** 2) + m.gamma * m.Q(s2, -k * s2, k)
    assert lhs == pytest.approx(rhs, rel=1e-12)


# ---------------------------------------------------------------- 网络与 TD 目标
def _nets(obs_dim=3, act_dim=2, max_action=2.0, seed=0):
    torch.manual_seed(seed)
    return make_actor(obs_dim, act_dim, max_action), make_critic(obs_dim, act_dim), make_critic(obs_dim, act_dim)


def test_network_shapes_and_action_bounds():
    actor, c1, _ = _nets()
    s = torch.randn(17, 3) * 100.0
    a = actor(s)
    assert a.shape == (17, 2)
    assert float(a.abs().max()) <= 2.0 + 1e-6
    assert c1(s, a).shape == (17,)


def test_td_target_ddpg_twin_smooth_and_done():
    actor, c1, c2 = _nets()
    B = 64
    torch.manual_seed(1)
    r, s2 = torch.randn(B), torch.randn(B, 3)
    d = (torch.rand(B) < 0.3).float()
    ddpg = TD3Config(gamma=0.9)
    with torch.no_grad():
        a2 = actor(s2)
        q1, q2 = c1(s2, a2), c2(s2, a2)
    y = td_target(r, s2, d, actor, c1, c2, ddpg, 2.0)
    assert torch.allclose(y, r + 0.9 * (1 - d) * q1, atol=1e-6)
    # 终止的样本：目标就是奖励本身
    assert torch.allclose(y[d == 1], r[d == 1])
    # 技巧 1：两个目标评论家取小，结果不大于单评论家
    twin = TD3Config(gamma=0.9, twin=True)
    y_twin = td_target(r, s2, d, actor, c1, c2, twin, 2.0)
    assert torch.allclose(y_twin, r + 0.9 * (1 - d) * torch.min(q1, q2), atol=1e-6)
    assert bool((y_twin <= y + 1e-6).all())
    # 技巧 3：目标动作加截断噪声。传入很大的标准正态噪声，应被截到 ±noise_clip·a_max，再截到动作范围
    smooth = TD3Config(gamma=0.9, smooth=True, target_noise=0.2, noise_clip=0.5)
    big = torch.full((B, 2), 100.0)
    a_s = (a2 + 0.5 * 2.0).clamp(-2.0, 2.0)
    y_s = td_target(r, s2, d, actor, c1, c2, smooth, 2.0, noise=big)
    with torch.no_grad():
        assert torch.allclose(y_s, r + 0.9 * (1 - d) * c1(s2, a_s), atol=1e-6)
    small = torch.full((B, 2), 0.5)            # 0.5 × 0.2 × 2 = 0.2，没超过截断
    y_s2 = td_target(r, s2, d, actor, c1, c2, smooth, 2.0, noise=small)
    with torch.no_grad():
        assert torch.allclose(y_s2, r + 0.9 * (1 - d) * c1(s2, (a2 + 0.2).clamp(-2, 2)), atol=1e-6)


def _batch(rng, n=64, obs_dim=3, act_dim=1):
    return {"obs": rng.normal(size=(n, obs_dim)).astype(np.float32),
            "act": rng.uniform(-1, 1, size=(n, act_dim)).astype(np.float32),
            "rew": rng.normal(size=n).astype(np.float32),
            "next_obs": rng.normal(size=(n, obs_dim)).astype(np.float32),
            "done": np.zeros(n, dtype=np.float32)}


def _flat(net):
    return torch.cat([p.detach().flatten() for p in net.parameters()]).clone()


def test_policy_delay_and_soft_update():
    torch.manual_seed(0)
    cfg = TD3Config.td3(tau=0.1)
    agent = Agent(3, 1, 1.0, cfg)
    rng = np.random.default_rng(0)
    a0, at0, ct0 = _flat(agent.actor), _flat(agent.actor_t), _flat(agent.critic1_t)
    c0 = _flat(agent.critic1)
    agent.update(_batch(rng))                        # 第 1 次：只更新评论家
    assert not torch.equal(_flat(agent.critic1), c0)
    assert torch.equal(_flat(agent.actor), a0)
    assert torch.equal(_flat(agent.actor_t), at0) and torch.equal(_flat(agent.critic1_t), ct0)
    agent.update(_batch(rng))                        # 第 2 次：演员 + 目标网络
    assert not torch.equal(_flat(agent.actor), a0)
    # 软更新：θ' = (1-τ)θ'_old + τθ_new
    expected = 0.9 * at0 + 0.1 * _flat(agent.actor)
    assert torch.allclose(_flat(agent.actor_t), expected, atol=1e-6)


def test_ddpg_mode_ignores_second_critic():
    torch.manual_seed(0)
    agent = Agent(3, 1, 1.0, TD3Config.ddpg())
    c2, c2t = _flat(agent.critic2), _flat(agent.critic2_t)
    rng = np.random.default_rng(1)
    a_before = _flat(agent.actor)
    agent.update(_batch(rng))
    assert not torch.equal(_flat(agent.actor), a_before)     # policy_delay = 1：每次都更新演员
    assert torch.equal(_flat(agent.critic2), c2) and torch.equal(_flat(agent.critic2_t), c2t)


def test_with_tricks_and_labels():
    base = TD3Config()
    assert with_tricks(base, False, False, False).label() == "DDPG"
    assert with_tricks(base, True, True, True) == TD3Config.td3()
    assert with_tricks(base, True, True, True).label() == "TD3"
    assert with_tricks(base, True, False, True).label() == "DDPG+双Q+平滑"


def test_discounted_returns():
    G = discounted_returns(np.array([1.0, 0.0, 2.0]), 0.5)
    assert np.allclose(G, [1.5, 1.0, 2.0])


# ---------------------------------------------------------------- 小问题上能学会
def test_actor_critic_learns_continuous_bandit():
    """一步问题（done=1）：r = -(a - 0.5 s)²，最优确定性策略 μ*(s) = 0.5 s。
    评论家回归 r，演员沿 ∇_a Q 上升，应学到斜率 ≈ 0.5。"""
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    cfg = TD3Config(actor_lr=3e-3, critic_lr=3e-3, hidden=(32, 32))
    agent = Agent(1, 1, 1.0, cfg)
    for _ in range(1000):
        s = rng.uniform(-1, 1, size=(64, 1)).astype(np.float32)
        a = rng.uniform(-1, 1, size=(64, 1)).astype(np.float32)
        r = -((a - 0.5 * s) ** 2)[:, 0]
        agent.update({"obs": s, "act": a, "rew": r.astype(np.float32), "next_obs": s,
                      "done": np.ones(64, dtype=np.float32)})
    s_test = np.linspace(-0.9, 0.9, 7)[:, None].astype(np.float32)
    mu = np.array([agent.act(x)[0] for x in s_test])
    assert np.max(np.abs(mu - 0.5 * s_test[:, 0])) < 0.08


def test_td3_learns_lane_keeping_quickly():
    """车道保持上短训练（2000 步）后，贪心策略的评估回报远高于随机策略（> 150，满分 200），评论家的量级合理。

    只检查 2 条评估 episode 的平均回报，不保证每条路都不出车道（换 10 条路评估时这个短训练的策略偶尔还会出车道）。"""
    cfg = TD3Config.td3(env_id="LaneKeep", gamma=0.9, total_steps=2000, start_steps=400,
                        eval_every=2000, eval_episodes=2, target_noise=0.05, noise_clip=0.125)
    out = train(cfg, seed=0)
    assert out["return"][-1] > 150          # 满分 200；随机策略约 5~10
    # 评论家的估计与实际折扣回报同一量级（γ=0.9 时上限 10）
    assert 0 < out["q_est"][-1] < 11


# ---------------------------------------------------------------- 过估计与平滑玩具
def test_overestimation_toy_statistics():
    res = overestimation_toy(0.4, n_trials=1500, seed=3)
    assert res["single"] > 10 * res["single_se"]               # 同一个评论家既挑又评：显著偏高
    assert abs(res["double"]) < 3.5 * res["double_se"]         # 独立评论家来评：无偏
    assert res["clipped"] < res["double"] < res["single"]      # 取小：偏低
    assert res["regret"] > 0
    # 噪声越大偏差越大
    assert overestimation_toy(0.1, 800, 1)["single"] < overestimation_toy(0.4, 800, 1)["single"]


def test_smoothing_is_expectation_and_removes_spike():
    rng = np.random.default_rng(0)
    sigma, clip, a = 0.15, 0.3, np.array([-0.62, 0.1])
    eps = np.clip(rng.normal(0, sigma, size=200_000), -clip, clip)
    mc = [spiky_critic(np.clip(x + eps, -1, 1)).mean() for x in a]
    assert np.allclose(smoothed(spiky_critic, a, sigma, clip), mc, atol=0.01)
    raw_best = A_GRID[np.argmax(spiky_critic(A_GRID))]
    smooth_best = A_GRID[np.argmax(smoothed(spiky_critic, A_GRID, 0.2, 0.5))]
    assert raw_best == pytest.approx(-0.6, abs=0.02)        # 没平滑：被假尖峰骗走
    assert smooth_best == pytest.approx(0.3, abs=0.05)      # 平滑后：回到真正的最优动作
    # 代价：真正峰值也被压低（期望 = 峰值 - 2σ²，这里截断前近似）
    assert smoothed(true_q, [0.3], 0.2, 0.5)[0] < true_q(0.3) - 0.05


def test_soft_update_time_constant():
    g, tau = 0.99, 0.005
    T = propagation_time_constant(g, tau)
    assert T == pytest.approx(20_000)
    q = soft_target_value(1.0, g, tau, 9000)
    q_inf = 1.0 / (1 - g)
    assert q[-1] == pytest.approx(q_inf * (1 - np.exp(-9000 / T)), rel=0.01)
    q2 = soft_target_value(1.0, g, tau, 9000, period=2)        # 延迟更新：慢一倍
    assert q2[-1] == pytest.approx(q_inf * (1 - np.exp(-9000 / (2 * T))), rel=0.01)


# ---------------------------------------------------------------- 车道保持环境
def test_lane_dynamics_and_reward():
    p = LaneKeepParams()
    ey, epsi = lane_step(0.0, 0.01, 0.0, 0.0, p)
    assert ey == pytest.approx(p.dt * p.v * np.sin(0.01))
    # 稳态过弯：前馈转角 L·κ 正好让航向误差不变
    kappa = 0.01
    a_ff = np.arctan(p.wheelbase * kappa) / p.delta_max
    _, epsi2 = lane_step(0.0, 0.0, a_ff, kappa, p)
    assert abs(epsi2) < 1e-12
    assert lane_reward(0, 0, 0.2, 0.2, p) == 1.0
    assert 0 < lane_reward(0.3, 0, 0, 0, p) == pytest.approx(0.5)


def test_road_curvature_bounded_and_continuous():
    p = LaneKeepParams()
    k = make_road(np.random.default_rng(0), p, 500)
    assert np.abs(k).max() <= p.kappa_max + 1e-12
    assert np.abs(np.diff(k)).max() <= 2 * p.kappa_max / p.ramp + 1e-12


def test_env_termination_and_truncation():
    env = LaneKeepEnv(horizon_override=50)
    obs, _ = env.reset(seed=0, road=np.zeros(100), init=(1.4, 0.05))
    assert obs.shape == (5,)
    term = False
    for _ in range(50):
        obs, r, term, trunc, info = env.step([1.0])          # 一直往左打满：很快出车道
        if term:
            break
    assert term and r == 0.0 and not trunc
    obs, _ = env.reset(road=np.zeros(100), init=(0.0, 0.0))
    for t in range(50):
        obs, r, term, trunc, _ = env.step([0.0])
    assert trunc and not term and r == pytest.approx(1.0)


def test_lqr_baseline_keeps_lane():
    pol = lqr_policy()
    rets = []
    for road, init in eval_roads(6, seed=11):
        out = rollout(pol, road, init)
        assert not out["offroad"]
        assert np.abs(out["ey"]).max() < 0.6
        rets.append(out["return"])
    assert np.mean(rets) > 190
