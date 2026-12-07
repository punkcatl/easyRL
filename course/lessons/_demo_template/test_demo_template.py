"""示例课测试：各课的 test_*.py 放在自己的目录下，命名 test_<slug 去掉编号>.py，避免同名。"""
import numpy as np

from rlcourse.algos._demo import greedy_path, run_eps_greedy, value_iteration
from rlcourse.envs import GaussianBandit, GridWorld, LAYOUTS


def test_eps_greedy_beats_random():
    rew_g, opt_g = [], []
    for seed in range(5):
        r, o = run_eps_greedy(GaussianBandit(seed=seed), 0.1, None, 1000, np.random.default_rng(seed))
        rew_g.append(r[-300:].mean())
        opt_g.append(o[-300:].mean())
    assert np.mean(opt_g) > 0.5          # 随机选只有 10%
    assert np.mean(rew_g) > 0.8


def test_value_iteration_reaches_goal_on_parking():
    env = GridWorld(LAYOUTS["parking"], pit_reward=-20.0, pit_terminal=True, slip=0.1)
    V, pi, deltas = value_iteration(env, 0.95)
    assert deltas[-1] < 1e-8
    path = greedy_path(env, pi)
    assert env.cell(path[-1]) == "G"
