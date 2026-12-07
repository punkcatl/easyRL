"""第 15 课测试：Dyna-Q 的正确性、学到的模型、奖励函数、CEM 规划器、集成模型。

全部用小规模设置（总时长 < 1 分钟）。
"""
import numpy as np
import pytest
import torch

from rlcourse.algos import model_based as M
from rlcourse.algos import model_based_mpc as P
from rlcourse.envs import CarFollowingEnv

torch.set_num_threads(1)


# ---------------------------------------------------------------------------
# 表格 Dyna
# ---------------------------------------------------------------------------
def test_mazes_have_expected_shortest_paths():
    # Sutton & Barto 图 8.2：Dyna 迷宫最短路径 14 步
    assert M.TabularMaze(M.DYNA_MAZE).shortest_path() == 14
    # 阻塞迷宫：变化前走右侧缺口更近，变化后只能绕左侧
    assert M.TabularMaze(M.BLOCKING_BEFORE).shortest_path() < M.TabularMaze(M.BLOCKING_AFTER).shortest_path()
    # 捷径迷宫：右侧开口后路径变短
    assert M.TabularMaze(M.SHORTCUT_AFTER).shortest_path() < M.TabularMaze(M.SHORTCUT_BEFORE).shortest_path()


def test_n0_is_exactly_q_learning():
    """n = 0 的 Dyna-Q 与一个独立手写的 Q-learning（同样的随机数流）逐步完全一致；n > 0 时每步 n+1 次更新。"""
    import random
    seed, n_eps, alpha, gamma, eps = 1, 3, 0.1, 0.95, 0.1
    r = M.run_dyna_maze(0, seed=seed, n_episodes=n_eps, snapshot_episode=None)
    assert r["n_updates"] == r["n_real"]
    # 独立实现的表格 Q-learning（第 05 课的写法），ε-greedy + 平局随机打破，使用相同的 random.Random 流
    env = M.TabularMaze(M.DYNA_MAZE)
    rng = random.Random(seed)
    Q = [[0.0] * 4 for _ in range(env.n_states)]
    steps = []
    for _ in range(n_eps):
        s, k = env.start, 0
        while True:
            if rng.random() < eps:
                a = rng.randrange(4)
            else:
                m = max(Q[s])
                best = [i for i, v in enumerate(Q[s]) if v == m]
                a = best[0] if len(best) == 1 else best[rng.randrange(len(best))]
            s2, rew, done = env.step(s, a)
            target = rew if done else rew + gamma * max(Q[s2])
            Q[s][a] += alpha * (target - Q[s][a])
            s, k = s2, k + 1
            if done:
                break
        steps.append(k)
    assert list(r["steps"]) == steps
    assert np.array_equal(r["Q"], np.array(Q))
    r5 = M.run_dyna_maze(5, seed=seed, n_episodes=n_eps, snapshot_episode=None)
    assert r5["n_updates"] == 6 * r5["n_real"]


def test_q_update_matches_formula():
    ag = M.DynaQ(3, n_actions=2, alpha=0.5, gamma=0.9, n_planning=0)
    ag.Q[1] = [2.0, 4.0]
    ag.q_update(0, 1, -1.0, 1, False)        # 目标 = -1 + 0.9*4 = 2.6；Q = 0 + 0.5*2.6
    assert ag.Q[0][1] == pytest.approx(1.3)
    ag.q_update(0, 0, 5.0, 1, True)          # 终止：目标 = r
    assert ag.Q[0][0] == pytest.approx(2.5)


def test_planning_converges_to_q_star_on_known_model():
    """模型完全已知（所有 (s,a) 都见过）时，只靠规划（Q-planning）就收敛到值迭代的 Q*。"""
    env = M.TabularMaze(M.DYNA_MAZE)
    Qstar = M.q_learning_value_iteration(M.DYNA_MAZE, gamma=0.95)
    ag = M.DynaQ(env.n_states, alpha=0.5, gamma=0.95, n_planning=0, seed=0)
    for s in range(env.n_states):
        if env.grid.wall[s] or env.grid.terminal[s]:
            continue
        for a in range(4):
            s2, r, d = env.step(s, a)
            ag.model[(s, a)] = (r, s2, d)
            ag.seen.append((s, a))
    ag.n_planning = 60_000
    ag.plan()
    free = [s for s in range(env.n_states) if not env.grid.wall[s] and not env.grid.terminal[s]]
    Q = ag.q_array()
    assert np.abs(Q[free] - Qstar[free]).max() < 1e-3
    # 起点价值 = γ^(最短步数-1)（到达终点那一步奖励 1）
    assert Qstar[env.start].max() == pytest.approx(0.95 ** 13)


def test_more_planning_learns_faster():
    """规划步数越多，前几个 episode 的总步数越少（10 个 seed 平均，Sutton 图 8.2 的结论）。"""
    def early_steps(n):
        return np.mean([M.run_dyna_maze(n, seed=s, n_episodes=6, snapshot_episode=None)["steps"][1:6].sum()
                        for s in range(10)])
    s0, s10 = early_steps(0), early_steps(10)
    assert s10 < 0.5 * s0
    # 规划后期找到接近最短的路径（ε-greedy 有少量绕路）
    r = M.run_dyna_maze(20, seed=0, n_episodes=40, snapshot_episode=None)
    assert np.mean(r["steps"][-10:]) < 20


def test_dyna_q_plus_finds_shortcut():
    """捷径迷宫：Dyna-Q+ 的探索奖励让它发现新捷径，后半段奖励率明显高于 Dyna-Q（各 3 个 seed）。"""
    def late_rate(kappa):
        c = np.array([M.run_changing_maze("shortcut", 50, kappa, seed=s, alpha=1.0) for s in range(3)])
        return (c[:, -1] - c[:, 4000]).mean()
    assert late_rate(1e-3) > 1.15 * late_rate(0.0)


# ---------------------------------------------------------------------------
# 学模型 + MPC
# ---------------------------------------------------------------------------
def test_car_reward_matches_env():
    """模型里打分用的奖励函数必须和真实环境逐步一致（含碰撞罚分）。"""
    env = CarFollowingEnv()
    rng = np.random.default_rng(0)
    for seed in range(3):
        obs, _ = env.reset(seed=seed)
        for _ in range(300):
            a = float(rng.uniform(-5, 2.0)) if seed < 2 else 2.0      # seed 2：一直加速直到撞车
            o2, r, term, trunc, _ = env.step(np.array([a], dtype=np.float32))
            rr, coll = P.car_reward(obs.astype(np.float64), a, o2.astype(np.float64))
            assert rr == pytest.approx(r, abs=1e-3)
            assert bool(coll) == term
            obs = o2
            if term or trunc:
                break
    assert term, "seed 2 应该撞车，用来检查碰撞罚分"


def test_physics_model_exact_when_lead_constant():
    """前车不加速时（hard_brake_prob=0 且前车加速度被置 0），物理模型的一步预测与环境完全一致。"""
    env = CarFollowingEnv(hard_brake_prob=0.0)
    obs, _ = env.reset(seed=0)
    env._lead_accel = lambda: 0.0
    for a in [1.0, -2.0, 0.5, 2.0]:
        o2, *_ = env.step(np.array([a], dtype=np.float32))
        pred = P.physics_step(obs.astype(np.float64), np.float64(a))
        assert np.allclose(pred, o2, atol=1e-5)
        obs = o2


def test_ensemble_shapes_member_diversity_and_numpy_matches_torch():
    """形状正确；不同成员的初始化不同（预测不同）；numpy 推理与 torch 前向一致。"""
    m = P.EnsembleModel(n_members=3, hidden=(16, 16), seed=0)
    x = np.random.default_rng(0).standard_normal((7, 4))
    out = m.predict(x, np.ones(7))
    assert out.shape == (3, 7, 4)
    out2 = m.predict(np.zeros((3, 7, 4)), np.zeros((3, 7)))
    assert out2.shape == (3, 7, 4)
    # 不同成员初始化不同 → 预测不同
    assert np.abs(out[0] - out[1]).max() > 1e-4
    # numpy 推理与 torch 前向一致
    xin = (np.concatenate([np.broadcast_to(x, (3, 7, 4)), np.ones((3, 7, 1)) / 3.0], -1) - 0.0) / 1.0
    with torch.no_grad():
        ref = m._net(torch.tensor(xin, dtype=torch.float32)).numpy() + x[None]
    assert np.allclose(out, ref, atol=1e-5)


def test_learned_model_fits_dynamics():
    """在 2000 条日志上训练后，一步预测误差远小于"预测不变"（s' = s）的误差，且在训练外数据上也成立。"""
    model, logs = P.fit_model_on_logs(2000, n_members=3, seed=0, n_steps=800, hidden=(32, 32))
    test = P.collect_logs(500, seed=99)
    mse_model = model.one_step_mse(test["obs"], test["act"], test["next_obs"]).mean()
    mse_still = ((test["next_obs"] - test["obs"]) ** 2).mean()
    assert mse_model < 0.2 * mse_still
    # 集成的分歧（认知不确定性）：在分布外数据（随机动作开出来的状态）上明显大于分布内
    env = CarFollowingEnv()
    rng = np.random.default_rng(5)
    ood = P.run_episode(env, P.random_policy(env, rng), seed=777)
    spread_in = model.predict(test["obs"], test["act"]).std(axis=0).mean()
    spread_ood = model.predict(ood["obs"], ood["act"]).std(axis=0).mean()
    assert spread_ood > 3 * spread_in


def test_cem_finds_optimum_of_simple_problem():
    """玩具模型（车距只受动作影响）+ 真实的跟车奖励：CEM 的解应接近用梯度优化器求出的最优值，且不比同预算随机打靶差。"""
    from scipy.optimize import minimize
    spec = P.CarSpec()

    def step(obs, act):
        nxt = np.array(obs, dtype=np.float64, copy=True)
        nxt[..., 0] = obs[..., 0] + act * 0.02          # 加速 → 车距变大（只是一个测试用玩具）
        nxt[..., 3] = act / 3.0
        return nxt
    obs0 = np.array([0.2, 0.5, 0.0, 0.0])                 # gap=10 m, v=15 → gap_des=27.5，需要"加距离"
    H = 5
    J = lambda a: float(P.rollout_returns(step, obs0, np.asarray(a)[None], spec, 1)[0, 0])  # noqa: E731
    best = max((minimize(lambda a: -J(a), x0, bounds=[(spec.a_min, spec.a_max)] * H, method="L-BFGS-B")
                for x0 in (np.zeros(H), np.full(H, spec.a_max), np.full(H, spec.a_min))), key=lambda o: -o.fun)
    j_opt = -best.fun
    cfg = P.PlannerConfig(horizon=H, population=100, n_elite=10, iters=5)
    plan_cem, r_cem = P.plan_actions(step, obs0, cfg, spec, np.random.default_rng(0))
    assert r_cem == pytest.approx(J(plan_cem), rel=1e-5)  # 返回的预测回报就是这条序列在模型里的回报
    assert plan_cem[0] > 1.0                               # 应该大力"加距离"
    assert r_cem >= j_opt - 0.05 * abs(j_opt)              # 与最优值相差不到 5%（采样优化器只能近似）
    plan_rs, r_rs = P.plan_actions(step, obs0, P.PlannerConfig(horizon=H, method="rs", population=100, iters=5),
                                   spec, np.random.default_rng(0))
    assert r_cem >= r_rs - 1e-6


def test_rollout_stops_reward_after_collision():
    """碰撞后轨迹终止：总奖励里罚分只算一次。"""
    spec = P.CarSpec()
    obs0 = np.array([0.02, 0.5, -0.5, 0.0])                # 车距 1 m，比前车快 5 m/s：必撞
    acts = np.full((1, 10), 2.0)
    total = P.rollout_returns(P.physics_step_fn(spec), obs0, acts, spec, n_models=1)
    assert -200 < float(total) < -100


def test_physics_mpc_avoids_collision_and_is_not_much_worse_than_acc():
    """已知模型的 MPC 在一个短场景里不撞车，且代价（−回报）不超过 ACC 基线的 1.2 倍（时域 10，小预算）。"""
    spec = P.CarSpec()
    ctrl = P.MPCController(P.physics_step_fn(spec), P.PlannerConfig(horizon=10, population=60, n_elite=8, iters=3),
                           spec, seed=0)
    ev = P.evaluate_policy(P.mpc_policy(ctrl), (101,), horizon=100)
    acc = P.evaluate_policy(P.acc_policy(CarFollowingEnv()), (101,), horizon=100)
    assert ev["collisions"] == 0
    assert acc["mean"] < 0 and ev["mean"] > 1.2 * acc["mean"]     # 回报为负：代价不超过 ACC 的 1.2 倍


def test_physics_open_loop_error_is_quadratic_when_lead_accelerates():
    """前车以恒定 1 m/s² 加速、物理模型假设它匀速：开环车距误差应恰好是 ½·a_L·(kΔt)²（误差随时域平方增长）。"""
    env = CarFollowingEnv(hard_brake_prob=0.0)
    obs0, _ = env.reset(seed=1)
    env._lead_accel = lambda: 1.0
    acts = np.full(20, 0.5)
    true = [obs0]
    for a in acts:
        o, *_ = env.step(np.array([a], dtype=np.float32))
        true.append(o)
    true = np.array(true)
    pred = P.open_loop_predictions(P.physics_step_fn(), obs0.astype(np.float64), acts, 1)[0]
    k = np.arange(21)
    err = (true[:, 0] - pred[:, 0]) * 50.0
    assert np.allclose(err, 0.5 * 1.0 * (k * 0.1) ** 2, atol=2e-3)


def test_optimism_metric():
    """乐观度 = (预测的 H 步回报 − 实际 H 步回报)/H 的平均。"""
    rewards = np.full(10, -1.0)
    assert P.optimism(np.full(10, -2.0), rewards, 2) == pytest.approx(0.0)      # 预测完全准确
    assert P.optimism(np.zeros(10), rewards, 2) == pytest.approx(1.0)           # 每步高估 1
