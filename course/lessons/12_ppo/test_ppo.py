"""第 12 课 PPO 的测试：裁剪目标的数值与梯度、价值裁剪、GAE、KL 估计无偏、替代目标的一阶性质、
网络维度与初始化、车道保持环境与 LQR 基线、小规模训练能学会、可复现。"""
import math

import numpy as np
import pytest
import torch

from rlcourse.algos.ppo import (PPOConfig, approx_kl_k3, clip_objective, clip_objective_grad, compute_gae,
                                gaussian_kl, make_actor_critic, ppo_loss, toy_surrogates, toy_true_J,
                                train_ppo)
from rlcourse.algos.ppo_lane_keeping import (LaneKeepingEnv, LaneKeepingParams, LaneKeepingVec, eval_roads,
                                             lane_step, lqr_lane_keeping, rollout)

torch.set_num_threads(1)


# ---------------------------------------------------------------------------
# 裁剪目标
# ---------------------------------------------------------------------------
def test_clip_objective_values():
    # 页面上的数值例子：ρ=1.5, Â=2, ε=0.2 -> min(3, 2.4) = 2.4
    assert clip_objective(1.5, 2.0, 0.2) == pytest.approx(2.4)
    # Â<0 时，ρ 变小被裁剪：ρ=0.5, Â=-1 -> min(-0.5, -0.8) = -0.8
    assert clip_objective(0.5, -1.0, 0.2) == pytest.approx(-0.8)
    # Â<0 且 ρ 变大：不裁剪，惩罚照单全收 ρ=1.5, Â=-1 -> min(-1.5, -1.2) = -1.5
    assert clip_objective(1.5, -1.0, 0.2) == pytest.approx(-1.5)
    # ε=∞ 退化成普通重要性采样目标 ρÂ
    r = np.linspace(0.1, 3, 30)
    assert np.allclose(clip_objective(r, 0.7, math.inf), 0.7 * r)
    # 裁剪目标永远是未裁剪目标的下界（悲观估计）
    rng = np.random.default_rng(0)
    rr, aa = rng.uniform(0, 3, 1000), rng.normal(size=1000)
    assert np.all(clip_objective(rr, aa, 0.2) <= rr * aa + 1e-12)


def test_clip_gradient_zero_outside_trust_region():
    """ρ 在"有利方向"超出 [1-ε, 1+ε] 后梯度为 0；其余情况梯度 = Â（与 torch 自动求导一致）。"""
    eps = 0.2
    ratios = torch.tensor([0.5, 0.9, 1.0, 1.1, 1.5, 0.5, 0.9, 1.1, 1.5], requires_grad=True)
    adv = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0])
    obj = torch.min(ratios * adv, torch.clamp(ratios, 1 - eps, 1 + eps) * adv).sum()
    obj.backward()
    expect = np.array([1, 1, 1, 1, 0, 0, -1, -1, -1], dtype=float)
    assert np.allclose(ratios.grad.numpy(), expect)
    assert np.allclose(clip_objective_grad(ratios.detach().numpy(), adv.numpy(), eps), expect)


def test_ppo_loss_equals_policy_gradient_at_ratio_one():
    """新旧策略相同（ρ=1）时，PPO 损失的梯度 = 普通策略梯度 -mean(Â ∇log π)。"""
    torch.manual_seed(0)
    net = make_actor_critic(4, 1)
    obs = torch.randn(64, 4)
    with torch.no_grad():
        act = net.dist(obs).sample()
        old_logp = net.dist(obs).log_prob(act).squeeze(-1)
    adv = torch.randn(64)
    logp = net.dist(obs).log_prob(act).squeeze(-1)
    v = net.value(obs)
    loss, info = ppo_loss(logp, old_logp, adv, v, v.detach(), v.detach(), clip_eps=0.2, vf_coef=0.0)
    g_ppo = torch.autograd.grad(loss, net.log_std, retain_graph=True)[0]
    pg = -(adv * logp).mean()
    g_pg = torch.autograd.grad(pg, net.log_std)[0]
    assert torch.allclose(g_ppo, g_pg, atol=1e-6)
    assert info["approx_kl"] == pytest.approx(0.0, abs=1e-7)
    assert info["clipfrac"] == 0.0
    assert info["pg_loss"] == pytest.approx(-adv.mean().item(), abs=1e-6)


def test_value_clipping_takes_pessimistic_branch():
    old_v = torch.tensor([0.0, 0.0])
    new_v = torch.tensor([1.0, 0.1])
    ret = torch.tensor([2.0, 2.0])
    # 样本 1：V 从 0 跳到 1，被裁到 0.2；max((1-2)², (0.2-2)²) = 3.24。样本 2：在范围内，(0.1-2)² = 3.61
    _, info = ppo_loss(torch.zeros(2), torch.zeros(2), torch.zeros(2), new_v, old_v, ret, 0.2, clip_vloss=0.2)
    assert info["v_loss"] == pytest.approx(0.5 * (3.24 + 3.61) / 2)
    _, info0 = ppo_loss(torch.zeros(2), torch.zeros(2), torch.zeros(2), new_v, old_v, ret, 0.2, clip_vloss=None)
    assert info0["v_loss"] == pytest.approx(0.5 * (1.0 + 3.61) / 2)


# ---------------------------------------------------------------------------
# GAE
# ---------------------------------------------------------------------------
def test_gae_limits_and_truncation():
    rng = np.random.default_rng(1)
    T, gamma = 6, 0.9
    r = rng.normal(size=(T, 1))
    v = rng.normal(size=(T, 1))
    term = np.zeros((T, 1), bool)
    term[-1] = True                                    # 最后一步终止
    nv = np.concatenate([v[1:], np.zeros((1, 1))])
    # λ=0：优势 = 单步 TD 误差
    adv0, _ = compute_gae(r, v, nv, term, term, gamma, 0.0)
    assert np.allclose(adv0, r + gamma * nv * (1 - term) - v)
    # λ=1：回报目标 = 蒙特卡洛折扣回报
    _, ret1 = compute_gae(r, v, nv, term, term, gamma, 1.0)
    G = np.zeros(T)
    g = 0.0
    for t in reversed(range(T)):
        g = r[t, 0] + gamma * g
        G[t] = g
    assert np.allclose(ret1[:, 0], G)
    # 截断（不是终止）：最后一步用 V(s_T) 自举
    vT = 3.0
    nv2 = nv.copy()
    nv2[-1] = vT
    end = term.copy()
    _, ret_tr = compute_gae(r, v, nv2, np.zeros_like(term), end, gamma, 1.0)
    assert ret_tr[-1, 0] == pytest.approx(r[-1, 0] + gamma * vT)
    assert ret_tr[0, 0] == pytest.approx(G[0] + gamma ** T * vT)


# ---------------------------------------------------------------------------
# KL 估计
# ---------------------------------------------------------------------------
def test_k3_kl_estimator_unbiased():
    """样本来自旧策略时，k3 = E[(ρ-1) - log ρ] 的均值等于解析 KL(旧‖新)。"""
    rng = np.random.default_rng(2)
    mu0, s0, mu1, s1 = 0.0, 0.6, 0.25, 0.5
    true = gaussian_kl(mu0, s0, mu1, s1)
    a = rng.normal(mu0, s0, 400_000)
    logr = (-0.5 * ((a - mu1) / s1) ** 2 - np.log(s1)) - (-0.5 * ((a - mu0) / s0) ** 2 - np.log(s0))
    est = approx_kl_k3(logr)
    assert est == pytest.approx(true, rel=0.03)
    # 和 torch 的解析 KL 对照
    t = torch.distributions.kl_divergence(torch.distributions.Normal(mu0, s0), torch.distributions.Normal(mu1, s1))
    assert true == pytest.approx(float(t), rel=1e-6)


# ---------------------------------------------------------------------------
# 一维转角实验：重要性采样替代目标无偏；裁剪目标是下界且在旧策略处一阶相同
# ---------------------------------------------------------------------------
def test_toy_surrogates_properties():
    mu = np.array([0.0, 0.1, 0.3, 1.0, 2.0])
    out = toy_surrogates(mu, mu_old=0.0, n_samples=400, eps=0.2, n_sets=300, seed=0)
    # 重要性采样估计的平均值 ≈ 真实提升（近处）
    is_mean = out["is"].mean(axis=0)
    assert np.allclose(is_mean[:3], out["true"][0, :3], atol=0.01)
    # 离旧策略越远，估计的标准差越大
    sd = out["is"].std(axis=0)
    assert sd[4] > 5 * sd[1]
    # 裁剪目标 ≤ 重要性采样目标
    assert np.all(out["clip"] <= out["is"] + 1e-12)
    # 在 μ = μ_old 处两者都等于 mean(Â) = 0
    assert np.allclose(out["is"][:, 0], 0.0, atol=1e-12) and np.allclose(out["clip"][:, 0], 0.0, atol=1e-12)
    # KL 解析式
    assert out["kl"][3] == pytest.approx(1.0 / (2 * 0.5 ** 2))
    # 真实期望奖励的闭式解与蒙特卡洛一致
    a = np.random.default_rng(3).normal(0.4, 0.5, 200_000)
    assert toy_true_J(0.4) == pytest.approx(np.exp(-(a - 1.0) ** 2 / (2 * 0.4 ** 2)).mean(), abs=3e-3)


# ---------------------------------------------------------------------------
# 网络
# ---------------------------------------------------------------------------
def test_actor_critic_shapes_and_init():
    torch.manual_seed(0)
    net = make_actor_critic(4, 1, log_std_init=-0.5)
    obs = torch.randn(32, 4)
    d = net.dist(obs)
    assert d.loc.shape == (32, 1) and d.scale.shape == (32, 1)
    assert net.value(obs).shape == (32,)
    assert torch.allclose(d.scale, torch.full((32, 1), math.exp(-0.5)))
    assert d.loc.abs().max() < 0.05                     # 输出层增益 0.01：初始均值几乎为 0
    W = net.actor[0].weight.detach()
    # 正交初始化：4 列互相正交、范数 = √2
    assert torch.allclose(W.T @ W, 2 * torch.eye(4), atol=1e-4)


# ---------------------------------------------------------------------------
# 环境与 LQR
# ---------------------------------------------------------------------------
def test_lane_dynamics_and_feedforward():
    p = LaneKeepingParams()
    # 直道、零误差、零转角：保持不动
    ey, epsi = lane_step(np.zeros(1), np.zeros(1), 0.0, 0.0, p)
    assert ey[0] == 0 and epsi[0] == 0
    # 定曲率弯道上，前馈转角 atan(Lκ) 让航向误差保持为 0（运动学自洽）
    k = 0.015
    ey, epsi = np.zeros(1), np.zeros(1)
    for _ in range(50):
        ey, epsi = lane_step(ey, epsi, np.arctan(p.wheelbase * k), k, p)
    assert abs(epsi[0]) < 1e-12 and abs(ey[0]) < 1e-12
    # 不打方向盘：车会冲向弯道外侧（左弯 κ>0 时 e_y 变负）
    ey, epsi = np.zeros(1), np.zeros(1)
    for _ in range(30):
        ey, epsi = lane_step(ey, epsi, 0.0, k, p)
    assert ey[0] < -1.0


def test_lqr_stable_and_beats_no_steer():
    p = LaneKeepingParams()
    pol, K = lqr_lane_keeping(p)
    A = np.array([[1, p.v * p.dt], [0, 1]])
    B = np.array([[0], [p.v * p.dt / p.wheelbase]])
    assert np.all(np.abs(np.linalg.eigvals(A - B @ K[None, :])) < 1)
    roads, ey0, epsi0 = eval_roads(8, params=p)
    r_lqr = rollout(pol, roads, ey0, epsi0, p)
    r_zero = rollout(lambda o: np.zeros(len(o)), roads, ey0, epsi0, p)
    assert r_lqr.mean() > 195 and r_zero.mean() < 100
    # 去掉前馈，弯道上会有稳态误差，回报下降
    pol_nf, _ = lqr_lane_keeping(p, feedforward=False)
    assert rollout(pol_nf, roads, ey0, epsi0, p).mean() < r_lqr.mean()


def test_vec_env_autoreset_and_gym_wrapper():
    p = LaneKeepingParams(horizon=20)
    env = LaneKeepingVec(3, seed=0, params=p)
    env.reset()
    n_done = 0
    for t in range(20):
        obs, r, term, trunc, final = env.step(np.zeros(3))
        assert not np.any(term & trunc)                # 终止与截断互斥
        done = term | trunc
        n_done += done.sum()
        assert np.all(env.t[done] == 0)                # 结束的环境已自动重置
        if done.any():                                 # final_obs 是旧 episode 的最后观测，obs 是新 episode 的
            assert not np.allclose(final[done], obs[done])
        assert np.all(np.abs(final[term, 0]) > p.half_width)   # 终止 = 出车道
    assert n_done >= 3 and len(env.completed_returns) == n_done
    g = LaneKeepingEnv(p)
    o, _ = g.reset(seed=1)
    assert o.shape == (4,)
    o2, r, te, tr, info = g.step(np.array([0.0]))
    assert o2.shape == (4,) and isinstance(r, float) and "e_y" in info


# ---------------------------------------------------------------------------
# 训练
# ---------------------------------------------------------------------------
def test_ppo_learns_lane_keeping_and_is_reproducible():
    cfg = PPOConfig(total_steps=6 * 1024, n_eval=4)
    a = train_ppo(cfg, seed=0, record_traj=False)
    assert a["eval_return"][0] < 60                    # 一开始几乎不会打方向（会冲出车道）
    assert a["eval_return"][-1] > 170                  # 6 轮更新后已经能稳稳保持车道
    assert np.all(a["kl"][1:] < 0.1)                   # 裁剪让每轮的策略变化很小
    b = train_ppo(PPOConfig(total_steps=2 * 1024, n_eval=4), seed=0, record_traj=False)
    c = train_ppo(PPOConfig(total_steps=2 * 1024, n_eval=4), seed=0, record_traj=False)
    assert np.allclose(b["eval_return"], c["eval_return"]) and np.allclose(b["kl"][1:], c["kl"][1:])
