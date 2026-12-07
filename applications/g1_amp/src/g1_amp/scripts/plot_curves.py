"""Learning-curve figures for docs/figures/ (parsed from results/<run>/train.log
and the checkpoint *.eval.json files).

Usage:
  python -m g1_amp.scripts.plot_curves            # all figures whose runs exist
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from g1_amp.scripts.common import APP, RESULTS

FIG = APP / "docs" / "figures"
# Validated categorical palette (dataviz reference instance, fixed order).
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"

LINE = re.compile(
  r"^it\s+(\d+) \| r_task ([\d.na]+) r_style ([\d.na]+) \| D loss ([\d.na]+) gp ([\d.na]+) "
  r"acc demo/agent ([\d.]+)/([\d.]+) \|.*?ep_len ([\d.na]+)"
)


def parse_log(run: str) -> dict[str, np.ndarray]:
  rows = []
  for line in (RESULTS / run / "train.log").read_text(errors="ignore").splitlines():
    m = LINE.match(line)
    if m:
      rows.append([float(x) for x in m.groups()])
  a = np.array(rows) if rows else np.zeros((0, 8))
  keys = ("it", "r_task", "r_style", "d_loss", "gp", "acc_demo", "acc_agent", "ep_len")
  return {k: a[:, i] for i, k in enumerate(keys)}


def smooth(y: np.ndarray, k: int = 25) -> np.ndarray:
  y = np.where(np.isfinite(y), y, np.nan)
  out = np.full_like(y, np.nan)
  for i in range(len(y)):
    w = y[max(0, i - k + 1) : i + 1]
    w = w[np.isfinite(w)]
    out[i] = w.mean() if len(w) else np.nan
  return out


def evals(run: str) -> dict[int, dict]:
  out = {}
  for f in (RESULTS / run).glob("model_*.eval.json"):
    m = re.match(r"model_(\d+)\.eval\.json$", f.name)
    if m:
      out[int(m.group(1))] = json.loads(f.read_text())
  return dict(sorted(out.items()))


def _style(ax, title: str, ylabel: str) -> None:
  ax.set_title(title, fontsize=10, color=INK, loc="left")
  ax.set_ylabel(ylabel, fontsize=9, color=INK2)
  ax.set_xlabel("iteration", fontsize=9, color=INK2)
  ax.grid(True, color=GRID, linewidth=0.8)
  ax.set_axisbelow(True)
  for s in ("top", "right"):
    ax.spines[s].set_visible(False)
  for s in ("left", "bottom"):
    ax.spines[s].set_color(INK2)
  ax.tick_params(colors=INK2, labelsize=8)


def _plt():
  import matplotlib

  matplotlib.use("Agg")
  import matplotlib.pyplot as plt

  plt.rcParams.update({"figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "font.size": 9})
  return plt


def _label_end(ax, x, y, text, color):
  i = np.where(np.isfinite(y))[0]
  if len(i):
    ax.annotate(text, (x[i[-1]], y[i[-1]]), xytext=(4, 0), textcoords="offset points",
                fontsize=8, color=INK, va="center")
    ax.plot([x[i[-1]]], [y[i[-1]]], "o", color=color, ms=4)


def fig_e1() -> None:
  runs = [("e1_r1", "r1: clip 0.02"), ("e1_r2", "r2: clip 0.2"), ("e1_r3", "r3: + MimicKit actions"),
          ("e1_r4", "r4: r3 + LR decay")]
  runs = [(r, l) for r, l in runs if (RESULTS / r / "train.log").exists()]
  if not runs:
    return
  plt = _plt()
  fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
  for i, (run, label) in enumerate(runs):
    d = parse_log(run)
    axes[0].plot(d["it"], smooth(d["ep_len"]) * 0.02, color=C[i], lw=2, label=label)
    axes[1].plot(d["it"], smooth(d["r_style"]), color=C[i], lw=2, label=label)
  # Deterministic survival at evaluated checkpoints (r3/r4, plus extra r3-setting seeds if present).
  evals_runs = [("e1_r3", "r3 (seed 0)", C[2], "-o"), ("e1_r4", "r4 (seed 0, LR decay)", C[3], "-o"),
                ("e1_s2", "r3 setting, seed 2", C[2], "--s"), ("e1_s3", "r3 setting, seed 3", C[2], ":^")]
  for run, label, color, style in evals_runs:
    e = {k: v for k, v in evals(run).items() if k >= 800}
    if e:
      axes[2].plot(list(e), [100 * v["survival_fraction"] for v in e.values()], style, color=color, lw=2, ms=5, label=label)
  _style(axes[0], "E1 training episode length (smoothed)", "seconds")
  _style(axes[1], "E1 style reward (smoothed)", "r_S")
  _style(axes[2], "E1 deterministic eval, 256 episodes", "% episodes surviving 10 s")
  axes[2].set_ylim(0, 100)
  for ax in axes:
    ax.legend(fontsize=7, frameon=False)
  fig.tight_layout()
  fig.savefig(FIG / "e1_curves.png", dpi=90)
  plt.close(fig)


def fig_e2() -> None:
  if not (RESULTS / "e2_r1" / "train.log").exists():
    return
  plt = _plt()
  d = parse_log("e2_r1")
  e = {k: v for k, v in evals("e2_r1").items() if "normalized_task_return" in v}
  fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
  axes[0].plot(d["it"], smooth(d["r_task"]), color=C[0], lw=2, label="task reward r_G")
  axes[0].plot(d["it"], smooth(d["r_style"]), color=C[1], lw=2, label="style reward r_S")
  axes[1].plot(d["it"], smooth(d["ep_len"]) * 0.02, color=C[0], lw=2, label="episode length")
  it = np.array(list(e))
  axes[2].plot(it, [v["normalized_task_return"] for v in e.values()], "-o", color=C[0], lw=2, ms=5, label="normalized task return")
  axes[2].plot(it, [v["survival_fraction"] for v in e.values()], "-o", color=C[1], lw=2, ms=5, label="survival fraction")
  axes[2].axhline(0.90, color=INK2, lw=1, ls="--")
  axes[2].annotate("paper Table 1: 0.90", (it.min(), 0.90), xytext=(0, 4), textcoords="offset points", fontsize=8, color=INK2)
  _style(axes[0], "E2 per-step rewards (smoothed)", "reward")
  _style(axes[1], "E2 training episode length (smoothed)", "seconds")
  _style(axes[2], "E2 deterministic eval", "fraction")
  axes[2].set_ylim(0.6, 1.0)
  axes[0].legend(fontsize=8, frameon=False, loc="center right")
  for ax in axes[1:]:
    ax.legend(fontsize=8, frameon=False, loc="lower right")
  fig.tight_layout()
  fig.savefig(FIG / "e2_curves.png", dpi=90)
  plt.close(fig)


def fig_e2_gait() -> None:
  files = [("model_1400_512", "iteration 1400"), ("model_4000_512", "iteration 4000 (best return)")]
  data = [(json.loads((RESULTS / "e2_r1" / f"{f}.eval.json").read_text()), l) for f, l in files
          if (RESULTS / "e2_r1" / f"{f}.eval.json").exists()]
  if not data:
    return
  plt = _plt()
  bins = list(data[0][0]["by_speed"]["flight_fraction"])
  x = np.arange(len(bins))
  w = 0.36
  fig, axes = plt.subplots(1, 2, figsize=(9, 3.3))
  for j, (key, title, scale, unit) in enumerate((("flight_fraction", "Flight-phase fraction by target speed", 100, "% of steps"),
                                                 ("stride_frequency_hz", "Stride frequency by target speed", 1, "Hz"))):
    ax = axes[j]
    for i, (d, label) in enumerate(data):
      vals = [scale * d["by_speed"][key][b] for b in bins]
      bars = ax.bar(x + (i - 0.5) * (w + 0.02), vals, w, color=C[i], label=label)
      for b, v in zip(bars, vals):
        ax.annotate(f"{v:.1f}" if scale == 100 else f"{v:.2f}", (b.get_x() + b.get_width() / 2, v),
                    xytext=(0, 2), textcoords="offset points", ha="center", fontsize=7, color=INK)
    ax.set_xticks(x, [f"{b} m/s" for b in bins])
    _style(ax, title, unit)
    ax.set_xlabel("target speed v*", fontsize=9, color=INK2)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
  fig.tight_layout()
  fig.savefig(FIG / "e2_gait.png", dpi=90)
  plt.close(fig)


def fig_e3() -> None:
  runs = [("e2_r1", "E2-r1 (paper)"), ("e3_nogp", "E3a: w_gp = 0"), ("e3_mimickit", "E3b: MimicKit variant"),
          ("e3_noreplay", "E3c: no replay buffer")]
  runs = [(r, l) for r, l in runs if (RESULTS / r / "train.log").exists()]
  if len(runs) < 2:
    return
  plt = _plt()
  fig, axes = plt.subplots(1, 4, figsize=(16, 3.4))
  for i, (run, label) in enumerate(runs):
    d = parse_log(run)
    m = d["it"] <= 2500
    axes[0].plot(d["it"][m], smooth(d["r_task"][m]), color=C[i], lw=2, label=label)
    axes[1].plot(d["it"][m], smooth(d["ep_len"][m]) * 0.02, color=C[i], lw=2, label=label)
    e = {k: v for k, v in evals(run).items() if k <= 2500 and "normalized_task_return" in v}
    if e:
      axes[2].plot(list(e), [v["normalized_task_return"] for v in e.values()], "-o", color=C[i], lw=2, ms=5, label=label)
      axes[3].plot(list(e), [v["discriminator"]["acc_agent"] for v in e.values()], "-o", color=C[i], lw=2, ms=5, label=label)
  _style(axes[3], "D accuracy on deterministic policy", "fraction classified as policy")
  axes[3].set_ylim(0, 1.02)
  _style(axes[0], "Task reward r_G (smoothed)", "reward")
  _style(axes[1], "Training episode length (smoothed)", "seconds")
  _style(axes[2], "Deterministic eval: normalized task return", "return")
  axes[0].legend(fontsize=7, frameon=False, loc="lower right")  # one shared legend (same runs in all panels)
  fig.tight_layout()
  fig.savefig(FIG / "e3_curves.png", dpi=90)
  plt.close(fig)


def main() -> None:
  FIG.mkdir(parents=True, exist_ok=True)
  for f in (fig_e1, fig_e2, fig_e2_gait, fig_e3):
    f()
  for p in sorted(FIG.glob("*.png")):
    print(f"{p.name}: {p.stat().st_size // 1024} KB")


if __name__ == "__main__":
  main()
