"""pytest 公共设置：把 course/ 与 course/site/ 加进 sys.path，限制线程数。"""
import os
import sys

COURSE = os.path.dirname(os.path.abspath(__file__))
for p in (COURSE, os.path.join(COURSE, "site")):
    if p not in sys.path:
        sys.path.insert(0, p)

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(var, "1")
# 测试不读写真实缓存目录
os.environ.setdefault("RLCOURSE_CACHE_DIR", os.path.join("/tmp", f"rlcourse-test-cache-{os.getuid()}"))
