"""rlcourse：easyRL 强化学习课程的算法包。

- rlcourse.envs    小环境（赌博机、网格世界、悬崖、跟车、换道），不依赖绘图
- rlcourse.algos   各课的算法实现（每课一个模块，归属见 docs/DEVELOPING.md）
- rlcourse.common  公共工具（随机种子、磁盘缓存、并行、回放缓冲、网络构建、统计）

本包不依赖 bokeh；页面相关代码在 course/site/ 与各课 build_page.py / figures.py 中。
"""
import os

COURSE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

__all__ = ["COURSE_DIR"]
