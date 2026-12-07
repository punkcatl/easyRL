"""Figures for docs/results.md (small PNGs in docs/figures/).

    python -m g1_supermimic.scripts.plot_curves

Reads TensorBoard logs and evaluation JSONs under ``results/``; figures whose data is
missing are skipped. Palette: the validated categorical order (blue, orange, aqua,
yellow, magenta, green); every chart carries a legend and/or direct labels, and the
same numbers are tabulated in results.md.
"""

from __future__ import annotations

import glob
import json
import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

APP = Path(__file__).resolve().parents[3]
RES = APP / "results"
FIG = APP / "docs" / "figures"
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"

plt.rcParams.update({
  "figure.dpi": 110, "savefig.dpi": 110, "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
  "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
  "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2.0, "legend.frameon": False,
  "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
})


def scalars(run: Path, tag: str) -> list[tuple[int, float]]:
  from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
  if not run.exists():
    return []
  ea = EventAccumulator(str(run), size_guidance={"scalars": 0})
  ea.Reload()
  return [(e.step, e.value) for e in ea.Scalars(tag)] if tag in ea.Tags()["scalars"] else []


def eval_curve(run: Path) -> list[tuple[float, float, int]]:
  """``(hours, mean normalized return, clips reaching the end)`` from hourly snapshot evaluations."""
  pts = []
  for f in glob.glob(str(run / "eval" / "policy_*.json")):
    m = re.search(r"policy_(\d+)s_it(\d+)", f)
    r = json.load(open(f))
    pts.append((int(m.group(1)) / 3600.0, r["mean_normalized_return"],
                round(r["fraction_tracked_to_end"] * len(r["per_start"]))))
  for f in glob.glob(str(run / "eval" / "model_*.json")):
    r = json.load(open(f))
    import torch
    ck = run / (Path(f).stem + ".pt")
    if ck.exists():
      h = torch.load(ck, map_location="cpu", weights_only=False)["wall_seconds"] / 3600.0
      pts.append((h, r["mean_normalized_return"], round(r["fraction_tracked_to_end"] * len(r["per_start"]))))
  return sorted(set(pts))


def save(fig, name: str) -> None:
  FIG.mkdir(parents=True, exist_ok=True)
  fig.tight_layout()
  fig.savefig(FIG / name)
  plt.close(fig)
  print(f"wrote {FIG / name}")


def smooth(xy, k=5):
  out = []
  for i in range(len(xy)):
    w = [v for _, v in xy[max(0, i - k + 1): i + 1]]
    out.append((xy[i][0], sum(w) / len(w)))
  return out


def fig_s2() -> None:
  run = RES / "s2_r1"
  nr = scalars(run, "Sim/normalized_return")
  if not nr:
    return
  seeds = [(RES / f"s2_seed{s}", f"seed {s}") for s in (1, 2) if (RES / f"s2_seed{s}").exists()]
  if (RES / "s8_repstate").exists():
    seeds.append((RES / "s8_repstate", "S8: official rep_state obs"))
  fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.0))
  for i, (r, label) in enumerate([(run, "seed 0 (S2-r1)")] + seeds):
    d = smooth(scalars(r, "Sim/normalized_return"))
    ax[0].plot([s / 1000 for s, _ in d], [v for _, v in d], color=C[i], label=label,
               ls="--" if label.startswith("S8") else "-")
  ax[0].axhline(0.82, color=INK2, lw=1, ls="--")
  ax[0].text(0.5, 0.835, "0.82", color=INK2, fontsize=8)
  ax[0].set(title="Training normalized return (single clip)", xlabel="iterations (k)", ylim=(0, 1), xlim=(0, 22))
  ax[0].legend(loc="lower right", fontsize=8)
  sim, im = smooth(scalars(run, "Sim/reward_per_step")), smooth(scalars(run, "Policy/imagined_reward_per_step"))
  ax[1].plot([s / 1000 for s, _ in sim], [v for _, v in sim], color=C[0], label="simulator")
  ax[1].plot([s / 1000 for s, _ in im], [v for _, v in im], color=C[1], label="imagined")
  ax[1].set(title="Reward per step (max 5.0), S2-r1", xlabel="iterations (k)")
  ax[1].legend(loc="lower right", fontsize=8)
  wm = scalars(run, "Loss/state")
  ax[2].plot([s / 1000 for s, _ in wm], [v for _, v in wm], color=C[0])
  ax[2].set(title="World-model loss on policy data, S2-r1", xlabel="iterations (k)", yscale="log")
  save(fig, "s2_curves.png")


def fig_s3_vs_s4() -> None:
  s3 = [p for p in eval_curve(RES / "s3_r1") if p[0] <= 10.05]
  runs = [("SuperMimic (S3)", s3, C[0]), ("PPO-Sim (S4-r1, BeyondMimic)", eval_curve(RES / "s4_r1"), C[1])]
  if (RES / "s4_r2" / "eval").exists():
    runs.append(("PPO-Sim re-tuned (S4-r2, non-paper)", eval_curve(RES / "s4_r2"), C[2]))
  if not s3:
    return
  fig, ax = plt.subplots(figsize=(5.6, 3.4))
  for label, pts, col in runs:
    if pts:
      ax.plot([0] + [h for h, _, _ in pts], [0] + [v for _, v, _ in pts], color=col, marker="o", ms=4, label=label)
  ax.axhline(0.82, color=INK2, lw=1, ls="--")
  ax.text(0.2, 0.835, "paper: SuperMimic 0.82 in 1.2 h (H100)", color=INK2, fontsize=7.5)
  ax.axhline(0.60, color=INK2, lw=1, ls=":")
  ax.text(0.2, 0.615, "paper: PPO-Sim 0.60 after 18 h", color=INK2, fontsize=7.5)
  ax.set(title="40 LAFAN1 clips: deterministic normalized return", xlabel="wall clock (h), shared RTX A4000",
         ylabel="normalized return", ylim=(0, 1), xlim=(0, 10.3))
  ax.legend(loc="center right", fontsize=7.5)
  save(fig, "s3_vs_s4.png")


def fig_s3_full() -> None:
  pts = eval_curve(RES / "s3_r1")
  if not pts:
    return
  fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.0))
  ax[0].plot([h for h, _, _ in pts], [v for _, v, _ in pts], color=C[0], marker="o", ms=3)
  ax[0].axhline(0.82, color=INK2, lw=1, ls="--")
  first = next((h for h, v, _ in pts if v >= 0.82), None)
  if first:
    ax[0].annotate(f"0.82 at {first:.1f} h", (first, 0.82), xytext=(first + 3, 0.55), color=INK,
                   arrowprops={"arrowstyle": "-", "color": INK2}, fontsize=8)
  ax[0].axvline(10.0, color=INK2, lw=1, ls=":")
  ax[0].text(10.3, 0.1, "resume", color=INK2, fontsize=8)
  ax[0].set(title="SuperMimic, 40 clips: normalized return", xlabel="cumulative wall clock (h)", ylim=(0, 1))
  ax[1].plot([h for h, _, _ in pts], [n for _, _, n in pts], color=C[0], marker="o", ms=3)
  ax[1].set(title="Clips tracked to the end (of 40)", xlabel="cumulative wall clock (h)", ylim=(0, 41))
  save(fig, "s3_full.png")


def fig_s5() -> None:
  names = [("h32_critic", "H32 critic"), ("h16_critic", "H16 critic"), ("h8_critic", "H8 critic"),
           ("h32_nocritic", "H32 no critic"), ("h16_nocritic", "H16 no critic"), ("h8_nocritic", "H8 no critic")]
  rows = []
  for d, label in names:
    nr = scalars(RES / f"s5_{d}", "Sim/normalized_return")
    if not nr:
      continue
    final = sum(v for _, v in nr[-5:]) / len(nr[-5:])
    hit = next((s for s, v in nr if v >= 0.82), None)
    rows.append((label, final, hit, "no critic" in label))
  if not rows:
    return
  fig, ax = plt.subplots(figsize=(6.0, 3.2))
  for i, (label, final, hit, nc) in enumerate(rows):
    ax.bar(i, final, width=0.6, color=C[1] if nc else C[0], edgecolor="#fcfcfb", linewidth=2)
    ax.text(i, final + 0.02, f"{final:.2f}\n" + (f"0.82 @ {hit / 1000:.1f}k it" if hit else "not reached"),
            ha="center", va="bottom", fontsize=7, color=INK)
  ax.axhline(0.82, color=INK2, lw=1, ls="--")
  ax.set_xticks(range(len(rows)), [r[0] for r in rows], rotation=20, fontsize=8)
  ax.set(title="S5-lite (single clip, 2 h each): final training normalized return", ylim=(0, 1.15))
  from matplotlib.patches import Patch
  ax.legend(handles=[Patch(color=C[0], label="with critic"), Patch(color=C[1], label="without critic")],
            loc="upper right", fontsize=8)
  save(fig, "s5_bars.png")


def fig_s6() -> None:
  f = RES / "s6" / "throughput.json"
  if not f.exists():
    return
  data = json.load(open(f))
  sim = sorted((r["num_envs"], r["physics_steps_per_s"], r["env_steps_per_s"]) for r in data
               if r.get("probe") == "sim" and "error" not in r)
  wm = {c: sorted((r["batch"], r["dynamics_steps_per_s"], r["imagination_steps_per_s"]) for r in data
                  if r.get("probe") == "wm" and "batch" in r and r["compile"] == c) for c in (False, True)}
  fig, ax = plt.subplots(figsize=(5.8, 3.6))
  series = [("MuJoCo-Warp physics (4 substeps)", [(n, p) for n, p, _ in sim], C[1], "-"),
            ("mjlab env.step (physics + managers)", [(n, e) for n, _, e in sim], C[1], "--"),
            ("world model: dynamics step (compile)", [(b, d) for b, d, _ in wm[True]], C[0], "-"),
            ("world model: dynamics step (eager)", [(b, d) for b, d, _ in wm[False]], C[0], "--"),
            ("imagination step incl. policy + heads (compile)", [(b, i) for b, _, i in wm[True]], C[2], "-")]
  for label, pts, col, ls in series:
    if pts:
      ax.plot([x for x, _ in pts], [y for _, y in pts], color=col, ls=ls, marker="o", ms=4, label=label)
  ax.set(xscale="log", yscale="log", xlabel="parallel envs / rollouts", ylabel="50 Hz steps per second",
         title="S6: throughput on an idle RTX A4000 (TF32)")
  ax.legend(fontsize=7, loc="upper left")
  save(fig, "s6_throughput.png")


def main() -> None:
  for fn in (fig_s2, fig_s3_vs_s4, fig_s3_full, fig_s5, fig_s6):
    try:
      fn()
    except Exception as e:  # noqa: BLE001 - one missing dataset should not stop the others
      print(f"skipped {fn.__name__}: {e}")


if __name__ == "__main__":
  os.chdir(APP)
  main()
