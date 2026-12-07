"""第 04 课：21 点（Blackjack）——快速模拟器 + 用模型精确求解的"标准答案"。

规则与 gymnasium 的 Blackjack-v1(sab=True) 完全一致（Sutton & Barto 例 5.1）：
- 无限副牌：每次抽到 1..10 的概率各 1/13，10 的概率 4/13（J/Q/K 都算 10）。
- 观测 (玩家点数, 庄家明牌 1..10, 是否有"可用的 A")；A 记 11 不爆时就记 11（可用 A）。
- 动作 0 = 停牌（stick），1 = 要牌（hit）。要牌爆掉 → −1；停牌后庄家要牌直到 ≥17，比大小 +1/0/−1；
  玩家起手就是"天和"（A + 10）且庄家不是天和 → +1。
gymnasium 版每局一百多 µs（每抽一张牌调用一次 np_random.choice，开销占大头）；这里用整数和预抽的牌，
每局约 10 µs（快 10 倍以上），
MC 控制跑 50 万回合十几秒。
test_monte_carlo.py 用统计检验确认两者回报分布一致。

精确解：庄家终点分布、任意（随机）策略的期望回报、最优策略都能用概率递推精确算出，
用来给 MC 的估计打分（真实 RL 里没有这个，这里只是为了教学对照）。
"""
from __future__ import annotations

from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import numpy as np

CARD_P = {k: (4 / 13 if k == 10 else 1 / 13) for k in range(1, 11)}
DECK = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 10, 10])
N_SUM, N_DEALER, N_USABLE = 32, 11, 2       # 与 gymnasium 的观测空间一致
N_STATES = N_SUM * N_DEALER * N_USABLE
STICK, HIT = 0, 1


def obs_index(score: int, dealer: int, usable: int) -> int:
    return (score * N_DEALER + dealer) * N_USABLE + usable


def index_obs(s: int) -> Tuple[int, int, int]:
    score, rest = divmod(s, N_DEALER * N_USABLE)
    dealer, usable = divmod(rest, N_USABLE)
    return score, dealer, usable


def _score(raw: int, ace: bool) -> Tuple[int, int]:
    """(按 A=1 的点数, 手里有没有 A) -> (点数, 是否可用 A)。"""
    if ace and raw + 10 <= 21:
        return raw + 10, 1
    return raw, 0


class _Shoe:
    """预先抽好一大批牌，按顺序发（比每次调用 rng 快得多）。"""

    def __init__(self, rng: np.random.Generator, chunk: int = 4096):
        self.rng, self.chunk = rng, chunk
        self.cards: List[int] = []
        self.i = 0

    def draw(self) -> int:
        if self.i >= len(self.cards):
            self.cards = DECK[self.rng.integers(0, 13, self.chunk)].tolist()
            self.i = 0
        c = self.cards[self.i]
        self.i += 1
        return c


class Blackjack:
    """MC 控制用的"任务"接口（见 monte_carlo.py 模块说明）。"""

    n_states = N_STATES
    n_actions = 2

    def __init__(self):
        self._shoes: Dict[int, _Shoe] = {}
        # 需要做决策的状态：硬点数 4..21、软点数（有可用 A）12..21，庄家明牌 1..10
        ds = [obs_index(sc, d, 0) for sc in range(4, 22) for d in range(1, 11)]
        ds += [obs_index(sc, d, 1) for sc in range(12, 22) for d in range(1, 11)]
        self.decision_states = np.array(sorted(ds))

    def _shoe(self, rng) -> _Shoe:
        sh = self._shoes.get(id(rng))
        if sh is None or sh.rng is not rng:
            sh = self._shoes[id(rng)] = _Shoe(rng)
        return sh

    def random_start(self, rng: np.random.Generator) -> Tuple[int, int]:
        """探索性起点：在所有决策状态里均匀选一个，第一个动作也均匀随机。"""
        s = int(self.decision_states[rng.integers(len(self.decision_states))])
        return s, int(rng.integers(2))

    def episode(self, rng: np.random.Generator, act, start: Optional[Tuple[int, int]] = None):
        shoe = self._shoe(rng)
        if start is None:
            c1, c2, d = shoe.draw(), shoe.draw(), shoe.draw()
            raw, ace = c1 + c2, (c1 == 1 or c2 == 1)
            natural = ace and raw == 11
            first_a = None
        else:
            score, d, usable = index_obs(start[0])
            raw, ace = (score - 10, True) if usable else (score, False)
            natural = False                       # 构造出来的手牌视为"要牌要到的"，不算天和
            first_a = start[1]
        hidden = shoe.draw()
        states, actions, rewards = [], [], []
        while True:
            score, usable = _score(raw, ace)
            s = obs_index(score, d, usable)
            a = first_a if (first_a is not None and not states) else act(s)
            states.append(s)
            actions.append(a)
            if a == HIT:
                c = shoe.draw()
                raw += c
                ace = ace or c == 1
                natural = False
                if raw > 21:
                    rewards.append(-1.0)
                    break
                rewards.append(0.0)
                continue
            # 停牌：庄家要牌到 ≥17
            d_raw, d_ace = d + hidden, (d == 1 or hidden == 1)
            d_nat = d_ace and d_raw == 11
            while _score(d_raw, d_ace)[0] < 17:
                c = shoe.draw()
                d_raw += c
                d_ace = d_ace or c == 1
            d_score = 0 if d_raw > 21 else _score(d_raw, d_ace)[0]
            r = float(np.sign(score - d_score))
            if natural and not d_nat:
                r = 1.0
            rewards.append(r)
            break
        return states, actions, rewards


# ---------------------------------------------------------------------------
# 精确解（概率递推）
# ---------------------------------------------------------------------------
@lru_cache(maxsize=None)
def _dealer_play(raw: int, ace: bool) -> Tuple[float, ...]:
    """庄家当前 (raw, ace) 时，最终点数分布：下标 0..4 对应 17..21，下标 5 = 爆牌。"""
    if raw > 21:
        return (0, 0, 0, 0, 0, 1.0)
    sc, _ = _score(raw, ace)
    if sc >= 17:
        out = [0.0] * 6
        out[sc - 17] = 1.0
        return tuple(out)
    out = np.zeros(6)
    for k, p in CARD_P.items():
        out += p * np.array(_dealer_play(raw + k, ace or k == 1))
    return tuple(out)


@lru_cache(maxsize=None)
def dealer_final_dist(showing: int) -> Tuple[np.ndarray, float]:
    """庄家明牌 showing 时：最终点数分布（17..21, 爆）与庄家天和的概率。"""
    dist = np.zeros(6)
    p_nat = 0.0
    for k, p in CARD_P.items():
        if {showing, k} == {1, 10}:
            p_nat += p
        dist += p * np.array(_dealer_play(showing + k, showing == 1 or k == 1))
    return dist, p_nat


def stick_value(score: int, showing: int) -> float:
    """非天和手牌点数 score（≤21）停牌的期望回报。"""
    dist, _ = dealer_final_dist(showing)
    v = dist[5]                                           # 庄家爆牌：赢
    for i, ds in enumerate(range(17, 22)):
        v += dist[i] * np.sign(score - ds)
    return float(v)


def natural_stick_value(showing: int) -> float:
    _, p_nat = dealer_final_dist(showing)
    return 1.0 - p_nat                                    # 庄家也天和则平局


def policy_values(hit_prob: np.ndarray):
    """任意（随机）策略的精确价值。hit_prob[s] = π(要牌 | s)，s 为观测编号（长度 N_STATES）。

    返回 (J, V, Q)：J = 发牌后的期望回报（对起手分布取期望）；
    V[s]、Q[s, a] 是非天和手牌在观测 s 下的精确价值（天和只出现在起手，单独处理）。
    """
    hit_prob = np.asarray(hit_prob, dtype=float)
    V = np.zeros(N_STATES)
    Q = np.zeros((N_STATES, 2))
    memo: Dict[Tuple[int, bool, int], float] = {}

    def v(raw: int, ace: bool, d: int) -> float:
        key = (raw, ace, d)
        if key in memo:
            return memo[key]
        sc, us = _score(raw, ace)
        s = obs_index(sc, d, us)
        q_stick = stick_value(sc, d)
        q_hit = 0.0
        for k, p in CARD_P.items():
            q_hit += p * (-1.0 if raw + k > 21 else v(raw + k, ace or k == 1, d))
        ph = hit_prob[s]
        val = ph * q_hit + (1 - ph) * q_stick
        memo[key] = val
        V[s], Q[s, STICK], Q[s, HIT] = val, q_stick, q_hit
        return val

    J = 0.0
    for d, pd in CARD_P.items():
        for c1, p1 in CARD_P.items():
            for c2, p2 in CARD_P.items():
                raw, ace = c1 + c2, (c1 == 1 or c2 == 1)
                if ace and raw == 11:                     # 天和
                    s = obs_index(21, d, 1)
                    q_hit = sum(p * v(11 + k, True, d) for k, p in CARD_P.items())  # 11+k ≤ 21，不会爆
                    val = hit_prob[s] * q_hit + (1 - hit_prob[s]) * natural_stick_value(d)
                else:
                    val = v(raw, ace, d)
                J += pd * p1 * p2 * val
    # 把所有可达的非天和状态都算一遍（有的状态从起手到不了，例如由 ES 构造的软 21）
    for d in range(1, 11):
        for raw in range(4, 22):
            v(raw, False, d)
        for raw in range(2, 12):
            v(raw, True, d)
    return float(J), V, Q


def optimal_policy():
    """精确最优策略（值迭代式的递推：点数只增不减，一遍就够）。返回 (hit[s] ∈ {0,1}, J*, Q*)。"""
    hit = np.zeros(N_STATES)
    memo: Dict[Tuple[int, bool, int], float] = {}
    Qs = np.zeros((N_STATES, 2))

    def v(raw, ace, d):
        key = (raw, ace, d)
        if key in memo:
            return memo[key]
        sc, us = _score(raw, ace)
        s = obs_index(sc, d, us)
        q_stick = stick_value(sc, d)
        q_hit = sum(p * (-1.0 if raw + k > 21 else v(raw + k, ace or k == 1, d)) for k, p in CARD_P.items())
        hit[s] = float(q_hit > q_stick)
        Qs[s] = (q_stick, q_hit)
        memo[key] = max(q_stick, q_hit)
        return memo[key]

    for d in range(1, 11):
        for raw in range(4, 22):
            v(raw, False, d)
        for raw in range(2, 12):
            v(raw, True, d)
    J, _, _ = policy_values(hit)
    return hit, J, Qs


def soft_hit_prob(Q: np.ndarray, eps: float) -> np.ndarray:
    """对 Q 的 ε-greedy 策略里"要牌"的概率（平局按 argmax 取停牌）。"""
    greedy_hit = (np.argmax(Q, axis=1) == HIT).astype(float)
    return eps / 2 + (1 - eps) * greedy_hit


# ---------------------------------------------------------------------------
# 重要性采样实验（Sutton & Barto 例 5.4 / 图 5.3）
# ---------------------------------------------------------------------------
IS_STATE = (13, 2, 1)          # 玩家软 13（A + 2），庄家明牌 2


def target_hit_prob() -> np.ndarray:
    """目标策略 π：点数 20、21 停牌，其余要牌（确定性）。"""
    h = np.zeros(N_STATES)
    for s in range(N_STATES):
        h[s] = float(index_obs(s)[0] < 20)
    return h


def is_true_value() -> float:
    """目标策略在 IS_STATE 的精确价值（Sutton 书中给出约 −0.27726）。"""
    _, V, _ = policy_values(target_hit_prob())
    return float(V[obs_index(*IS_STATE)])


def sample_is_episodes(n: int, behaviour_hit: float, rng: np.random.Generator):
    """从 IS_STATE 出发、按行为策略 b（每步以 behaviour_hit 要牌）向量化地跑 n 个回合。

    返回 (ρ, G)：ρ = Π π(A_t|S_t) / b(A_t|S_t)，G = 回合回报。
    """
    raw = np.full(n, 3)                      # A + 2：按 A=1 计 3 点
    ace = np.ones(n, dtype=bool)
    alive = np.ones(n, dtype=bool)           # 还在做决策
    rho = np.ones(n)
    G = np.zeros(n)
    stick = np.zeros(n, dtype=bool)
    while alive.any():
        sc = np.where(ace & (raw + 10 <= 21), raw + 10, raw)
        hit = rng.random(n) < behaviour_hit
        target_hits = sc < 20
        # 行为动作与目标策略一致时 ρ 乘 1/b(a|s)，否则 π(a|s)=0 → ρ = 0
        ratio = np.where(hit == target_hits, np.where(hit, 1 / behaviour_hit, 1 / (1 - behaviour_hit)), 0.0)
        rho = np.where(alive, rho * ratio, rho)
        do_hit = alive & hit
        do_stick = alive & ~hit
        stick |= do_stick
        cards = DECK[rng.integers(0, 13, n)]
        raw = np.where(do_hit, raw + cards, raw)
        ace = ace | (do_hit & (cards == 1))
        bust = do_hit & (raw > 21)
        G[bust] = -1.0
        alive = alive & ~do_stick & ~bust
    # 停牌的回合：庄家（明牌 2）要牌到 ≥17
    p_sc = np.where(ace & (raw + 10 <= 21), raw + 10, raw)
    d_raw = 2 + DECK[rng.integers(0, 13, n)]
    d_ace = d_raw == 3                       # 暗牌是 A
    while True:
        d_sc = np.where(d_ace & (d_raw + 10 <= 21), d_raw + 10, d_raw)
        need = stick & (d_sc < 17)
        if not need.any():
            break
        cards = DECK[rng.integers(0, 13, n)]
        d_raw = np.where(need, d_raw + cards, d_raw)
        d_ace = d_ace | (need & (cards == 1))
    d_final = np.where(d_raw > 21, 0, d_sc)
    G = np.where(stick, np.sign(p_sc - d_final), G)
    return rho, G


# ---------------------------------------------------------------------------
# 页面用的实验（结果由 figures.py 缓存）
# ---------------------------------------------------------------------------
CONTROL_METHODS = {
    "es": "探索性起点 ES",
    "eps0": "同策略 ε = 0（不探索）",
    "eps0.05": "同策略 ε = 0.05",
    "eps0.1": "同策略 ε = 0.1",
    "eps0.2": "同策略 ε = 0.2",
    "eps0.4": "同策略 ε = 0.4",
    "off": "离策略 + 加权 IS（b 均匀随机）",
}


def run_control(method: str, seed: int, n_episodes: int, checkpoints):
    """跑一种 MC 控制方法，在每个检查点记录：
    greedy_J（贪心策略的精确期望回报 = 评估表现）、behaviour_J（产生数据的策略的期望回报 = 训练表现）、
    greedy（贪心策略，每个观测 0/1）。"""
    from rlcourse.algos.monte_carlo import mc_control_es, mc_control_eps_soft, mc_control_off_policy

    task = Blackjack()
    rng = np.random.default_rng(seed)
    if method == "es":
        _, snaps = mc_control_es(task, n_episodes, rng, checkpoints)
        eps = None
    elif method == "off":
        _, snaps = mc_control_off_policy(task, n_episodes, rng, checkpoints)
        eps = 1.0                                         # 行为策略：均匀随机
    else:
        eps = float(method[3:])
        _, snaps = mc_control_eps_soft(task, n_episodes, eps, rng, checkpoints)
    gJ, bJ, pols = [], [], []
    for Q in snaps:
        greedy_hit = (np.argmax(Q, axis=1) == HIT).astype(float)
        gJ.append(policy_values(greedy_hit)[0])
        bJ.append(np.nan if eps is None else policy_values(soft_hit_prob(Q, eps))[0])
        pols.append(greedy_hit.astype(np.int8))
    return {"greedy_J": np.array(gJ), "behaviour_J": np.array(bJ), "greedy": np.array(pols)}


def is_experiment(behaviour_hit: float, n_runs: int, n_episodes: int, seed: int):
    """n_runs 次独立实验，每次 n_episodes 个回合；返回普通 / 加权 IS 的运行估计 (n_runs, n_episodes)，
    以及前 n 个回合里 ρ > 0 的回合数 n_valid（为 0 时加权 IS 的分母为 0，按惯例记 0）。"""
    from rlcourse.algos.monte_carlo import ordinary_is, weighted_is

    rng = np.random.default_rng(seed)
    ois = np.zeros((n_runs, n_episodes), dtype=np.float32)
    wis = np.zeros((n_runs, n_episodes), dtype=np.float32)
    n_valid = np.zeros((n_runs, n_episodes), dtype=np.int32)
    rho_all, G_all = sample_is_episodes(n_runs * n_episodes, behaviour_hit, rng)
    for i in range(n_runs):
        sl = slice(i * n_episodes, (i + 1) * n_episodes)
        ois[i] = ordinary_is(rho_all[sl], G_all[sl])
        wis[i] = weighted_is(rho_all[sl], G_all[sl])
        n_valid[i] = np.cumsum(rho_all[sl] > 0)
    return ois, wis, n_valid
