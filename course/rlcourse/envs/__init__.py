"""课程用的小环境（不依赖绘图；连续/驾驶环境遵循 gymnasium API）。

- bandit.GaussianBandit / BernoulliBandit       01 课：多臂赌博机
- gridworld.GridWorld / make_cliff / LAYOUTS     02~07 课：带显式转移模型 P 的网格世界与悬崖
- car_following.CarFollowingEnv                  跟车（纵向）：连续或离散加速度，00/08/15/17 课
- lane_change.LaneChangeEnv                      三车道换道决策（离散元动作），17 课（11 课 make_env 可选）

highway-env（gymnasium.make("highway-v0")）也已安装，但较慢；课程实验优先用这里的轻量环境。
"""
from .bandit import BernoulliBandit, GaussianBandit
from .car_following import CarFollowingEnv, acc_baseline
from .gridworld import ACTIONS, LAYOUTS, GridWorld, make_cliff
from .lane_change import LaneChangeEnv

__all__ = [
    "GaussianBandit", "BernoulliBandit",
    "GridWorld", "make_cliff", "LAYOUTS", "ACTIONS",
    "CarFollowingEnv", "acc_baseline",
    "LaneChangeEnv",
]
