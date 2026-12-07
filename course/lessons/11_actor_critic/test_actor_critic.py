"""第 11 课 Actor-Critic 与 GAE 的测试：验证优势估计、偏差-方差性质、损失函数与 A2C 的正确性。"""
import numpy as np
import pytest

from rlcourse.algos.actor_critic import (RoadChain, VecEnv, _build_net, a2c_loss, advantage_stats, compute_gae,
                                         critic_with_error, exact_gae_bias, expected_deltas, gae_weights,
                                         nstep_advantage, sampled_gae, td_errors, train_a2c)


def _random_traj(T=12, seed=0, gamma=0.9):
    rng = np.random.default_rng(seed)
    r = rng.normal(size=T)
    v = rng.normal(size=T)
    nv = np.append(v[1:], rng.normal())       # 同一局里 V(s_{t+1}) 就是下一个 V(s_t)
    return r, v, nv


# ---------------------------------------------------------------------------
# GAE 的代数性质
# ---------------------------------------------------------------------------
def test_gae_lambda0_is_td_error():
    r, v, nv = _random_traj()
    z = np.zeros(len(r), bool)
    ends = z.copy()
    ends[-1] = True
    adv, ret = compute_gae(r, v, nv, z, ends, 0.9, 0.0)
    assert np.allclose(adv, td_errors(r, v, nv, z, 0.9))
    assert np.allclose(ret, r + 0.9 * nv)            # λ=0 的回归目标就是 TD 目标


def test_gae_lambda1_is_mc_return_minus_v():
    """λ=1、episode 在末尾终止：A_t = G_t − V(s_t)（蒙特卡洛回报，不用评论家自举）。"""
    r, v, nv = _random_traj()
    term = np.zeros(len(r), bool)
    term[-1] = True
    adv, ret = compute_gae(r, v, nv, term, term, 0.9, 1.0)
    G = np.array([sum(0.9 ** k * r[t + k] for k in range(len(r) - t)) for t in range(len(r))])
    assert np.allclose(adv, G - v)
    assert np.allclose(ret, G)


@pytest.mark.parametrize("lam", [0.0, 0.3, 0.8, 0.95, 1.0])
def test_gae_equals_weighted_nstep(lam):
    """GAE(λ) = Σ_n (1−λ)λ^{n−1} A^(n)，rollout 末尾不够的权重全部给最长的那个（原理第 8 步）。"""
    gamma, T = 0.9, 10
    r, v, nv = _random_traj(T, seed=1, gamma=gamma)
    z = np.zeros(T, bool)
    ends = z.copy()
    ends[-1] = True
    adv, _ = compute_gae(r, v, nv, z, ends, gamma, lam)
    for t in range(T):
        n_max = T - t
        w = gae_weights(lam, n_max)
        A_n = [nstep_advantage(r, v, nv, z, ends, gamma, n)[t] for n in range(1, n_max + 1)]
        assert np.isclose(adv[t], np.dot(w, A_n)), (t, adv[t], np.dot(w, A_n))
    assert np.isclose(gae_weights(lam, 50).sum(), 1.0)


def test_gae_termination_and_truncation():
    """终止后不自举；截断照样自举；两者都切断递推（下一步属于新的一局）。"""
    gamma, lam = 0.9, 0.8
    r = np.array([1.0, 1.0, 1.0, 1.0])
    v = np.array([5.0, 4.0, 3.0, 2.0])
    nv = np.array([4.0, 7.0, 2.0, 8.0])      # 第 1 步后终止（nv=7 必须被忽略）；第 3 步后截断（nv=8 要用）
    term = np.array([False, True, False, False])
    ends = np.array([False, True, False, True])
    adv, _ = compute_gae(r, v, nv, term, ends, gamma, lam)
    d = np.array([1 + 0.9 * 4 - 5, 1 - 4, 1 + 0.9 * 2 - 3, 1 + 0.9 * 8 - 2])
    expect = np.array([d[0] + gamma * lam * d[1], d[1], d[2] + gamma * lam * d[3], d[3]])
    assert np.allclose(adv, expect)


def test_gae_batched_matches_columns():
    rng = np.random.default_rng(3)
    T, N = 16, 5
    r, v, nv = rng.normal(size=(T, N)), rng.normal(size=(T, N)), rng.normal(size=(T, N))
    term = rng.random((T, N)) < 0.1
    ends = term | (rng.random((T, N)) < 0.05)
    ends[-1] = True
    adv, ret = compute_gae(r, v, nv, term, ends, 0.99, 0.95)
    for j in range(N):
        a1, r1 = compute_gae(r[:, j], v[:, j], nv[:, j], term[:, j], ends[:, j], 0.99, 0.95)
        assert np.allclose(adv[:, j], a1) and np.allclose(ret[:, j], r1)


# ---------------------------------------------------------------------------
# 精确小 MDP 上的偏差-方差
# ---------------------------------------------------------------------------
def test_roadchain_bellman():
    chain = RoadChain()
    gamma = 0.95
    V, Q = chain.exact(gamma)
    # V = Σ_a π(a) Q(s,a)，Q = r + γ P V
    assert np.allclose(V, Q @ chain.pi)
    Vf = np.append(V, 0.0)
    for a in range(2):
        assert np.allclose(Q[:, a], -1 + gamma * chain.P[a, :chain.n] @ Vf)
    assert np.allclose(chain.P.sum(-1), 1.0)


def test_gae_bias_properties():
    """准确的评论家：任何 λ 都无偏；不准的评论家：λ=1 无偏，λ=0 有偏，且偏差随 λ 增大而减小（这个例子里）。"""
    chain = RoadChain()
    gamma = 0.95
    V, _ = chain.exact(gamma)
    for lam in (0.0, 0.5, 1.0):
        assert abs(exact_gae_bias(chain, gamma, V, 3, 1, lam)) < 1e-8
    Vh = critic_with_error(V, 0.3, seed=11)
    b = [np.mean([exact_gae_bias(chain, gamma, Vh, s, a, lam) ** 2 for s in range(chain.n) for a in range(2)])
         for lam in (0.0, 0.5, 0.9, 1.0)]
    assert b[-1] < 1e-8
    assert b[0] > 0.5
    assert all(x > y for x, y in zip(b, b[1:]))


def test_expected_deltas_match_sampling():
    chain = RoadChain()
    gamma = 0.9
    V, _ = chain.exact(gamma)
    Vh = critic_with_error(V, 0.3, seed=2)
    H = 60
    md = expected_deltas(chain, gamma, Vh, 2, 0, H)
    # λ=0 只含 δ_0；λ=0.8、1 把后面的 E[δ_k]（k ≥ 1，状态分布递推）也加权进来
    for lam, seed in ((0.0, 5), (0.8, 6), (1.0, 7)):
        est = sampled_gae(chain, gamma, Vh, 2, 0, lam, M=20000, H=H, seed=seed)
        exact = md @ ((gamma * lam) ** np.arange(H))
        assert abs(est.mean() - exact) < 4 * est.std() / np.sqrt(len(est)), (lam, est.mean(), exact)
    # 逐项：E[δ_k] 与采样的 δ_k 均值一致（检验递推的每一步，不只是第 0 步）
    Vf = np.append(Vh, 0.0)
    states, rewards, alive = chain.sample(2, 0, 20000, H, np.random.default_rng(8))
    delta = np.where(alive, rewards + gamma * Vf[states[:, 1:]] - Vf[states[:, :-1]], 0.0)
    se = delta.std(0) / np.sqrt(len(delta)) + 1e-12
    assert np.all(np.abs(delta.mean(0)[:20] - md[:20]) < 4.5 * se[:20])


def test_gae_lambda1_unbiased_statistically():
    """统计检验：评论家很不准时，λ=1 的样本均值落在 Q − V̂ 的 4σ 置信区间内；λ=0 则显著偏离。"""
    chain = RoadChain()
    gamma = 0.9
    V, Q = chain.exact(gamma)
    Vh = critic_with_error(V, 0.5, seed=11)
    s0, a0 = 1, 1
    target = Q[s0, a0] - Vh[s0]
    e1 = sampled_gae(chain, gamma, Vh, s0, a0, 1.0, M=20000, H=150, seed=0)
    e0 = sampled_gae(chain, gamma, Vh, s0, a0, 0.0, M=20000, H=150, seed=1)
    se1, se0 = e1.std() / np.sqrt(len(e1)), e0.std() / np.sqrt(len(e0))
    assert abs(e1.mean() - target) < 4 * se1
    assert abs(e0.mean() - target) > 10 * se0


def test_advantage_stats_tradeoff():
    """方差随 λ 增大；准确评论家时 λ* = 0；评论家不准时 λ* 移到中间。"""
    chain = RoadChain()
    lams = np.linspace(0, 1, 6)
    good = advantage_stats(chain, 0.95, 0.0, lams, nsteps=(1, 4), M=400, H=120, seed=0)
    bad = advantage_stats(chain, 0.95, 0.3, lams, nsteps=(1, 4), M=400, H=120, seed=0)
    assert np.all(np.diff(good["var"]) > 0)
    assert np.max(good["bias2"]) < 1e-8
    assert np.argmin(good["mse"]) == 0
    assert 0 < np.argmin(bad["mse"]) < len(lams) - 1
    assert bad["mse"][-1] > bad["mse"].min() * 1.5


# ---------------------------------------------------------------------------
# 网络、损失、VecEnv
# ---------------------------------------------------------------------------
def test_net_shapes_and_initial_policy_near_uniform():
    import torch

    torch.manual_seed(0)
    net = _build_net(4, 3, 16)
    obs = torch.randn(7, 4)
    d = net.dist(obs)
    assert d.probs.shape == (7, 3)
    assert net.value(obs).shape == (7,)
    assert torch.allclose(d.probs, torch.full((7, 3), 1 / 3), atol=0.02)   # 小增益初始化


def test_a2c_loss_values_and_gradient():
    import torch

    torch.manual_seed(1)
    net = _build_net(4, 2, 8)
    obs = torch.randn(5, 4)
    act = torch.tensor([0, 1, 1, 0, 1])
    adv = torch.tensor([1.0, -2.0, 0.5, 0.0, 3.0])
    ret = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
    loss, info = a2c_loss(net, obs, act, adv, ret, vf_coef=0.5, ent_coef=0.01)
    with torch.no_grad():
        logits = net.actor(obs)
        logp_all = torch.log_softmax(logits, -1)
        logp = logp_all[torch.arange(5), act]
        ent = -(logp_all.exp() * logp_all).sum(-1).mean()
        v = net.critic(obs).squeeze(-1)
        pg = -(logp * adv).mean()
        vl = 0.5 * ((ret - v) ** 2).mean()
    assert np.isclose(info["pg"], float(pg), atol=1e-6)
    assert np.isclose(info["v"], float(vl), atol=1e-6)
    assert np.isclose(info["entropy"], float(ent), atol=1e-6)
    assert np.isclose(float(loss), float(pg + 0.5 * vl - 0.01 * ent), atol=1e-6)
    # 演员梯度 = −mean(Â ∇log π)：只看 pg 项（vf=ent=0）。对 softmax 的 logits，∂log π(a)/∂logits = onehot(a) − π，
    # 所以对演员最后一层偏置的梯度应是 −mean(Â · (onehot − π))（手算，不经 autograd）
    net.zero_grad()
    a2c_loss(net, obs, act, adv, ret, 0.0, 0.0)[0].backward()
    with torch.no_grad():
        probs = torch.softmax(net.actor(obs), -1)
        onehot = torch.nn.functional.one_hot(act, 2).float()
        g_bias = -(adv[:, None] * (onehot - probs)).mean(0)
    last_bias = list(net.actor.parameters())[-1]
    assert last_bias.shape == (2,)
    assert torch.allclose(last_bias.grad, g_bias, atol=1e-6)
    # 演员损失不应给评论家梯度
    assert all(p.grad is None or float(p.grad.abs().sum()) == 0 for p in net.critic.parameters())


def test_vecenv_truncation_gives_true_last_obs():
    import gymnasium as gym

    def env5():
        return gym.wrappers.TimeLimit(gym.make("CartPole-v1").unwrapped, max_episode_steps=5)

    venv = VecEnv("CartPole-v1", 2, seed=0)
    venv.envs = [env5() for _ in range(2)]
    refs = [env5() for _ in range(2)]                # 参照：同样种子、同样动作，但不自动重置
    for i, (e, ref) in enumerate(zip(venv.envs, refs)):
        venv.obs[i] = e.reset(seed=i)[0]
        ref.reset(seed=i)
    for t in range(5):
        acts = np.zeros(2, int) + (t % 2)
        nxt, rew, term, trunc = venv.step(acts)
        last = np.stack([ref.step(int(a))[0] for ref, a in zip(refs, acts)])
        assert np.allclose(nxt, last)                # 每一步的 next_obs 都是真实下一观测
    assert trunc.all() and not term.any()
    assert not np.allclose(nxt, venv.obs)            # 截断那一步 next_obs 是最后观测，venv.obs 已重置
    assert np.all(np.abs(venv.obs) <= 0.05 + 1e-6)   # CartPole 初始观测在 ±0.05 内
    assert len(venv.finished) == 2 and venv.finished[0][2] == 5


# ---------------------------------------------------------------------------
# 端到端：小规模 A2C 能学会（CartPole）
# ---------------------------------------------------------------------------
def test_a2c_learns_cartpole_quickly():
    from rlcourse.common import set_torch_threads

    set_torch_threads(1)
    out = train_a2c("CartPole-v1", seed=0, total_steps=20_000, n_envs=8, n_steps=16, lam=0.95,
                    n_points=10, eval_episodes=0)
    c = out["curve"]
    assert c[0] < 40                       # 随机策略：每局约 20 步
    assert c[-3:].mean() > 2.5 * c[0]      # 2 万步后平均回报明显提高
    assert out["expl_var"][-1] > 0.0       # 评论家确实学到了东西
    assert out["entropy"][-1] < out["entropy"][0]
