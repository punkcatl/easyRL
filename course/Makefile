# easyRL 强化学习课程一键命令（在 course/ 目录下运行）
#   make test                         pytest：tests/ + lessons/*/test_*.py
#   make test LESSON=08_dqn           只跑公共测试 + 这一课的测试
#   make pages                        逐课运行 lessons/*/build_page.py，再生成首页
#   make page LESSON=08_dqn           只生成一课 + 首页
#   make index                        只生成首页
#   make shot LESSON=08_dqn           headless chrome 截图到 /tmp/rlcourse-shots/（检查排版）
#   make clean-cache [LESSON=08_dqn]  删除训练缓存 .cache/（或某一课的）
# 环境：conda env rl-course（见 docs/DEVELOPING.md）

PYTHON ?= $(HOME)/miniconda3/envs/rl-course/bin/python
CHROME ?= /usr/bin/google-chrome
LESSON ?=
THREADS ?= 2
# 清空外部 PYTHONPATH，避免系统/ROS 的包混进 conda 环境；限制 BLAS/torch 线程（多个 agent 共用 12 核）
PYENV = env PYTHONPATH= OMP_NUM_THREADS=$(THREADS) MKL_NUM_THREADS=$(THREADS) OPENBLAS_NUM_THREADS=$(THREADS)

.PHONY: test pages page index shot clean-cache

test:
ifeq ($(LESSON),)
	$(PYENV) $(PYTHON) -m pytest
else
	$(PYENV) $(PYTHON) -m pytest tests lessons/$(LESSON)
endif

pages:
	@set -e; for f in lessons/[0-9]*/build_page.py lessons/_demo_template/build_page.py; do \
	  [ -f "$$f" ] || continue; echo "== $$f"; $(PYENV) $(PYTHON) $$f; \
	done
	$(PYENV) $(PYTHON) site/build_index.py

page:
	@test -n "$(LESSON)" || (echo "用法: make page LESSON=08_dqn" && exit 1)
	$(PYENV) $(PYTHON) lessons/$(LESSON)/build_page.py
	$(PYENV) $(PYTHON) site/build_index.py

index:
	$(PYENV) $(PYTHON) site/build_index.py

# 整页长截图：WIDTH x HEIGHT 可调；首页用 make shot（不带 LESSON）
WIDTH ?= 1400
HEIGHT ?= 9000
shot:
	@mkdir -p /tmp/rlcourse-shots
	@f=$(if $(LESSON),lessons/$(LESSON)/index.html,site/index.html); \
	 out=/tmp/rlcourse-shots/$(if $(LESSON),$(LESSON),index).png; \
	 timeout 120 $(CHROME) --headless=new --disable-gpu --no-sandbox --hide-scrollbars \
	   --virtual-time-budget=8000 --window-size=$(WIDTH),$(HEIGHT) --screenshot=$$out "file://$(CURDIR)/$$f" 2>/dev/null; \
	 echo "截图: $$out"

clean-cache:
	rm -rf .cache/$(LESSON)
