"""第 17 课测试：奖励分量与"主动撞车"阈值、换道环境的元动作、观测解码、TTC 安全层、
跟车 MPC 的最优性与稳定性、三种混合动作接口、执行器模型、Huber 截断大惩罚的梯度、highway-env 观测转换。"""
import numpy as np
import pytest
import torch

from rlcourse.algos import driving as D
from rlcourse.envs.lane_change import FASTER, KEEP, LEFT, RIGHT, SLOWER


# ---------------------------------------------------------------- 奖励
def test_reward_parts_sum_and_collision():
    w = D.RewardWeights(speed=1.0, collision=7.0, lane_change=0.2, comfort=0.5, offset=-1.0)
    r, parts = D.lane_reward(w, v_hat=0.6, changed=True, jerk=4.0, collision=False)
    assert r == pytest.approx(sum(parts.values()))
    assert r == pytest.approx(0.6 - 1.0 - 0.2 - 0.5 * 0.16)
    r, parts = D.lane_reward(w, v_hat=0.9, changed=True, jerk=10.0, collision=True)
    assert r == -7.0 and parts["collision"] == -7.0 and parts["speed"] == 0.0
    # 负向奖励：速度项 ∈ [−1, 0]
    neg = D.RewardWeights(offset=-1.0, lane_change=0.0)
    assert D.lane_reward(neg, 0.0, False, 0.0, False)[0] == pytest.approx(-1.0)
    assert D.lane_reward(neg, 1.0, False, 0.0, False)[0] == pytest.approx(0.0)


def test_survival_value_and_crash_threshold_match_brute_force():
    gamma, T = 0.95, 80
    for r_bar in (-0.5, -0.2, 0.3):
        brute = sum(r_bar * gamma ** k for k in range(T))
        assert D.survival_value(r_bar, gamma, T) == pytest.approx(brute)
    # 负的每步奖励：碰撞惩罚小于 |V_survive| 时撞车更划算；正的每步奖励：w_c = 0 也不划算
    v = D.survival_value(-0.5, gamma, T)
    assert D.crash_is_better(-0.5, abs(v) - 0.1, gamma, T)
    assert not D.crash_is_better(-0.5, abs(v) + 0.1, gamma, T)
    assert not D.crash_is_better(0.3, 0.0, gamma, T)


def test_min_safe_ttc_is_exact_stopping_condition():
    closing, a_b, t_r = 12.0, 6.0, 0.5
    ttc = D.min_safe_ttc(closing, a_b, t_r)
    gap = ttc * closing
    # 反应 t_r 后以 a_b 制动：相对位移正好等于 gap
    dist = closing * t_r + closing ** 2 / (2 * a_b)
    assert gap == pytest.approx(dist)

    # 独立的数值仿真：前车匀速，自车先匀速 t_r 秒再以 a_b 制动，直到相对速度为 0
    def min_gap(g0, dt=1e-4):
        g, dv, t = g0, closing, 0.0
        while dv > 0:
            g -= dv * dt
            if t >= t_r:
                dv -= a_b * dt
            t += dt
        return g
    assert abs(min_gap(gap)) < 0.01                    # 间距 = TTC·Δv 时刚好贴上
    assert min_gap(0.9 * gap) < -0.5                   # TTC 再小 10% 就会撞


# ---------------------------------------------------------------- 换道环境
def test_meta_actions_are_markov_speed_changes():
    p = D.LaneEnvParams(n_cars=0)
    env = D.DrivingLaneEnv(D.RewardWeights(), p)
    env.reset(seed=0)
    env.v = 20.0
    env.step(FASTER)
    assert env.v == pytest.approx(20.0 + p.a_acc * env.dt)
    env.step(SLOWER)
    assert env.v == pytest.approx(21.0 - p.a_brake * env.dt)
    v = env.v
    for a in (KEEP, LEFT, RIGHT):
        _, _, _, _, info = env.step(a)
        assert env.v == pytest.approx(v)
    # 加速度 / jerk 记录与速度差一致
    env.v = 25.0
    env.a_long = 0.0
    _, _, _, _, info = env.step(SLOWER)
    assert info["a"] == pytest.approx(-p.a_brake)
    assert info["jerk"] == pytest.approx(-p.a_brake / env.dt)


def test_decode_obs_recovers_nearest_neighbors():
    env = D.DrivingLaneEnv()
    obs, _ = env.reset(seed=3)
    for _ in range(5):
        obs, *_ = env.step(KEEP)
    d = D.decode_obs(obs)
    assert d["lane"] == env.lane and d["v"] == pytest.approx(env.v, abs=1e-4)
    for lane in range(3):
        m = env.cars[:, 0] == lane
        dxs, vs = env.cars[m, 1], env.cars[m, 2]
        front = dxs >= 0
        if front.any() and dxs[front].min() < 100:
            i = np.argmin(np.where(front, dxs, np.inf))
            assert d["front"][lane][0] == pytest.approx(dxs[i], abs=1e-3)
            assert d["front"][lane][1] == pytest.approx(vs[i], abs=1e-3)
        rear = dxs < 0
        if rear.any() and -dxs[rear].max() < 100:
            i = np.argmax(np.where(rear, dxs, -np.inf))
            assert d["rear"][lane][0] == pytest.approx(-dxs[i], abs=1e-3)
            assert d["rear"][lane][1] == pytest.approx(vs[i], abs=1e-3)


def _obs(lane, v, front=None, rear=None):
    """手工构造观测：front/rear = {车道: (中心距离, 车速)}。"""
    feats = []
    for l in range(3):
        f = (front or {}).get(l)
        r = (rear or {}).get(l)
        feats += [f[0] / 100, (f[1] - v) / 10] if f else [1.0, 0.0]
        feats += [abs(r[0]) / 100, (r[1] - v) / 10] if r else [1.0, 0.0]
    onehot = [1.0 if i == lane else 0.0 for i in range(3)]
    return np.array(feats + onehot + [(v - 15) / 15], dtype=np.float32)


def test_action_risk_ttc_values():
    obs = _obs(1, 26.0, front={1: (30.0, 20.0)}, rear={0: (-12.0, 30.0)})
    ttc, gap = D.action_risk(obs, KEEP)
    assert gap == pytest.approx(25.0, abs=1e-3) and ttc == pytest.approx(25.0 / 6.0, rel=1e-3)
    ttc, _ = D.action_risk(obs, SLOWER)                    # 车速 26 → 23
    assert ttc == pytest.approx(25.0 / 3.0, rel=1e-3)
    ttc, gap = D.action_risk(obs, LEFT)                    # 左车道后车 7 m、快 4 m/s
    assert gap == pytest.approx(7.0, abs=1e-3) and ttc == pytest.approx(7.0 / 4.0, rel=1e-3)


def test_shield_overrides_only_unsafe_actions():
    obs = _obs(1, 28.0, front={1: (15.0, 18.0)}, rear={0: (-8.0, 30.0)})
    # 首选加速（前车很近）→ 被改写；左换道（后车太近）也不安全；右车道空 → 选右
    a, ov = D.shield_action(obs, [FASTER, LEFT, RIGHT, KEEP, SLOWER], ttc_min=3.0)
    assert ov and a == RIGHT
    # 安全的首选不改
    a, ov = D.shield_action(obs, [RIGHT, KEEP], ttc_min=3.0)
    assert a == RIGHT and not ov
    # 全都不安全：不选会立刻重叠的动作
    obs2 = _obs(0, 30.0, front={0: (8.0, 15.0), 1: (6.0, 15.0)}, rear={1: (-3.0, 30.0)})
    a, ov = D.shield_action(obs2, [FASTER], ttc_min=3.0)
    assert D.action_risk(obs2, a)[1] >= 0.0


def test_shield_reduces_collisions_of_random_policy():
    rng = np.random.default_rng(0)
    plain = D.evaluate_lane(lambda o: list(rng.permutation(5)), 15)
    rng = np.random.default_rng(0)
    safe = D.evaluate_lane(lambda o: list(rng.permutation(5)), 15, shield_ttc=3.0)
    assert plain["collision"] >= 0.3
    assert safe["collision"] <= 0.1
    rule = D.evaluate_lane(lambda o: D.rule_ranked(o), 10)
    assert rule["collision"] == 0.0 and rule["speed"] > 20.0


# ---------------------------------------------------------------- 跟车 MPC
def _mpc_cost(mpc, U, e0, dv0, a_prev):
    """独立地按预测模型逐步模拟，计算 MPC 代价（不用堆叠矩阵）。"""
    q_e, q_v, r_a, r_j = mpc.weights
    e, dv, J, ap = e0, dv0, 0.0, a_prev
    for a in U:
        e = e + mpc.dt * dv - (0.5 * mpc.dt ** 2 + mpc.h * mpc.dt) * a
        dv = dv - mpc.dt * a
        J += q_e * (e / 10) ** 2 + q_v * (dv / 5) ** 2 + r_a * (a / 3) ** 2 + r_j * ((a - ap) / 3) ** 2
        ap = a
    return J


def test_mpc_first_move_is_optimal():
    mpc = D.LinearMPC(N=10, q_e=2.0, r_j=0.3)
    e0, dv0, ap = -4.0, 1.5, 0.4
    # 用梯度为零求整段最优序列（数值 Hessian），与解析增益给出的第一步比较
    N = mpc.N
    f = lambda U: _mpc_cost(mpc, U, e0, dv0, ap)
    eps = 1e-4
    H = np.zeros((N, N))
    g = np.zeros(N)
    U0 = np.zeros(N)
    for i in range(N):
        ei = np.eye(N)[i] * eps
        g[i] = (f(U0 + ei) - f(U0 - ei)) / (2 * eps)
        for j in range(N):
            ej = np.eye(N)[j] * eps
            H[i, j] = (f(U0 + ei + ej) - f(U0 + ei - ej) - f(U0 - ei + ej) + f(U0 - ei - ej)) / (4 * eps ** 2)
    U_star = -np.linalg.solve(H, g)
    gap = e0 + mpc.d0 + mpc.h * 20.0
    assert mpc.solve_unclipped(gap, 20.0, 20.0 + dv0, ap) == pytest.approx(U_star[0], rel=1e-3, abs=1e-4)


def test_mpc_closed_loop_converges_and_weights_matter():
    def run(q_e):
        mpc = D.LinearMPC(q_e=q_e)
        gap, v, vl, ap = 40.0, 20.0, 20.0, 0.0          # 期望间距 35 m，多出 5 m
        errs = []
        for _ in range(100):
            a = mpc(gap, v, vl, ap)
            gap += mpc.dt * (vl - v) - 0.5 * mpc.dt ** 2 * a
            v += mpc.dt * a
            ap = a
            errs.append(gap - (5 + 1.5 * v))
        return np.abs(errs)
    e_lo, e_hi = run(0.3), run(5.0)
    assert e_hi[-1] < 0.05 and e_lo[-1] < 0.5            # 闭环收敛
    assert e_hi[15] < e_lo[15]                           # 跟踪权重大 → 收敛更快


# ---------------------------------------------------------------- 混合接口与执行器
def test_hybrid_interfaces():
    env_r = D.HybridCarEnv("residual")
    env_w = D.HybridCarEnv("weights")
    env_p = D.HybridCarEnv("pure")
    for e in (env_r, env_w, env_p):
        e.reset(seed=5)
    c = env_r.env
    a_mpc = env_r.mpc(c.gap, c.v_ego, c.v_lead, c.a_prev)
    assert env_r.command([0.0]) == pytest.approx(a_mpc)          # 残差 0 = 纯 MPC
    assert env_w.command([0.0, 0.0]) == pytest.approx(a_mpc)     # 权重倍率 1 = 纯 MPC
    assert env_w.mpc.weights == env_w.base_weights               # 调完权重要恢复
    assert env_p.command([1.0]) == pytest.approx(2.0) and env_p.command([-1.0]) == pytest.approx(-5.0)
    assert env_r.command([1.0]) == pytest.approx(min(a_mpc + 1.0, 2.0))
    # 加大跟踪权重：同一状态下的动作幅度更大
    env_w.env.gap = env_w.env.gap_desired() + 2.0
    env_w.env.v_lead = env_w.env.v_ego
    env_w.env.a_prev = 0.0
    a_base, a_hi = env_w.command([0.0, 0.0]), env_w.command([1.0, 0.0])
    assert 0.0 < a_base < a_hi < 2.0


def test_actuator_lag_and_brake_gain():
    env = D.HybridCarEnv("pure", D.Plant(lag=0.3, brake_gain=0.7))
    env.reset(seed=0)
    k = D.CAR_DT / (0.3 + D.CAR_DT)
    a1 = env.actuate(-4.0)
    assert a1 == pytest.approx(k * (-2.8))
    a2 = env.actuate(-4.0)
    assert a2 == pytest.approx(a1 + k * (-2.8 - a1))
    env2 = D.HybridCarEnv("pure", D.Plant(brake_gain=0.7))
    env2.reset(seed=0)
    assert env2.actuate(1.5) == pytest.approx(1.5)              # 加速不打折
    # 域随机化：同一 seed 抽到同一组参数
    e3 = D.HybridCarEnv("pure", D.Plant(randomize=True))
    e3.reset(seed=11)
    p1 = (e3.lag, e3.brake_gain)
    e3.reset(seed=12)
    e3.reset(seed=11)
    assert (e3.lag, e3.brake_gain) == p1


def test_matched_mpc_is_safe_and_comfort_mpc_is_not():
    for name, plant in D.PLANTS.items():
        ev = D.evaluate_car(D.mpc_policy_u("residual"), "residual", plant, n_episodes=4,
                            mpc_weights=D.MPC_MATCHED)
        assert ev["collision"] == 0.0, name
    # "舒适型" MPC 重罚加速度：制动打折时会追尾（这正是 RL 混合实验要修的问题）
    ev = D.evaluate_car(D.mpc_policy_u("residual"), "residual", D.PLANTS["制动效能只有 70%"], n_episodes=10)
    assert ev["collision"] > 0.0


# ---------------------------------------------------------------- 损失函数：Huber 截断大惩罚
def test_huber_caps_collision_gradient_but_mse_does_not():
    from rlcourse.algos.dqn import huber
    grads = {}
    for loss in ("huber", "mse"):
        out = []
        for target in (-50.0, -100.0):
            q = torch.zeros(1, requires_grad=True)
            delta = torch.tensor([target]) - q
            L = huber(delta).mean() if loss == "huber" else (0.5 * delta ** 2).mean()
            L.backward()
            out.append(float(q.grad))
        grads[loss] = out
    assert grads["huber"][0] == pytest.approx(grads["huber"][1])     # 罚 50 和罚 100 梯度一样
    assert grads["mse"][1] == pytest.approx(2 * grads["mse"][0])      # MSE：梯度与误差成正比


# ---------------------------------------------------------------- highway-env 观测转换
def test_highway_features_shape_and_consistency():
    pytest.importorskip("highway_env")
    env = D.make_highway({"vehicles_count": 8, "duration": 2})
    env.reset(seed=0)
    obs = D.highway_features(env)
    assert obs.shape == (16,) and obs.dtype == np.float32
    d = D.decode_obs(obs)
    ego = env.unwrapped.vehicle
    assert d["lane"] == ego.lane_index[2]
    assert d["v"] == pytest.approx(ego.speed, abs=1e-3)
    # 每条车道最近的前车 / 后车：与 road.vehicles 直接算出的结果一致
    others = [(o.lane_index[2], o.position[0] - ego.position[0], o.speed)
              for o in env.unwrapped.road.vehicles if o is not ego]
    for lane in range(3):
        fr = [(dx, s) for l, dx, s in others if l == lane and 0 <= dx < 99.9]
        re = [(-dx, s) for l, dx, s in others if l == lane and -99.9 < dx < 0]
        if fr:
            dx, s = min(fr)
            assert d["front"][lane][0] == pytest.approx(dx, abs=1e-3)
            assert d["front"][lane][1] == pytest.approx(s, abs=1e-3)
        if re:
            dx, s = min(re)
            assert d["rear"][lane][0] == pytest.approx(dx, abs=1e-3)
            assert d["rear"][lane][1] == pytest.approx(s, abs=1e-3)
    env.close()
