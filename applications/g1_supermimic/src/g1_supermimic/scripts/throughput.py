"""S6: throughput of the world model vs. MuJoCo-Warp, and per-update timings (paper Figure 5a).

One measurement = one 50 Hz control step for every env/rollout in the batch.

- MuJoCo-Warp ("sim"): physics only (``decimation`` = 4 substeps of 5 ms) and the full
  mjlab ``env.step`` (physics + managers), each size in a fresh subprocess.
- World model ("wm"): the dynamics step (3x2048 MLP + semi-implicit integration) and the
  full imagination step (policy + dynamics + analytic reward / termination / observation
  heads), TF32, with and without ``torch.compile``.
- Per-update timings at a given config: world-model update and policy update.

    python -m g1_supermimic.scripts.throughput --out results/s6/throughput.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

DATA_DIR = Path.home() / "Desktop/myRL/data/lafan1_g1/npz"


def _sync_time(fn, warmup: int, reps: int) -> float:
  for _ in range(warmup):
    fn()
  torch.cuda.synchronize()
  t = time.time()
  for _ in range(reps):
    fn()
  torch.cuda.synchronize()
  return (time.time() - t) / reps


def sim_probe(num_envs: int) -> dict:
  from mjlab.envs import ManagerBasedRlEnv

  from g1_supermimic.task.tracking_cfg import supermimic_tracking_env_cfg

  env = ManagerBasedRlEnv(supermimic_tracking_env_cfg(str(DATA_DIR / "walk1_subject1.npz"), num_envs=num_envs),
                          device="cuda:0")
  env.reset()
  a = torch.zeros(num_envs, env.action_manager.total_action_dim, device="cuda:0")

  def physics():
    for _ in range(env.cfg.decimation):
      env.sim.step()

  t_phys = _sync_time(physics, 20, 100)
  t_env = _sync_time(lambda: env.step(a + 0.05 * torch.randn_like(a)), 10, 50)
  env.close()
  return {"probe": "sim", "num_envs": num_envs, "physics_steps_per_s": num_envs / t_phys,
          "env_steps_per_s": num_envs / t_env, "physics_ms": t_phys * 1e3, "env_step_ms": t_env * 1e3}


def wm_probes(sizes: list[int], compile_flags: list[bool]) -> list[dict]:
  from g1_supermimic.policy.imagination import Imagination
  from g1_supermimic.policy.networks import MotionTrackingActor
  from g1_supermimic.runner.runner import apply_compile
  from g1_supermimic.scripts.probe import _parts, _states
  from g1_supermimic.task.observations import NUM_GOAL_FRAMES
  from g1_supermimic.wm.dynamics import Dynamics

  torch.backends.cuda.matmul.allow_tf32 = True
  out = []
  for comp in compile_flags:
    rep, ctx, motion, default, n = _parts("cuda")
    dyn = Dynamics(rep, n, ctx.output_dim, torch.full((n,), 0.25), default).cuda().eval()
    actor = MotionTrackingActor(NUM_GOAL_FRAMES * (2 * n + 6), 3 * n + 6, n).cuda().eval()
    if comp:
      apply_compile(rep, dyn)
    imag = Imagination(dyn, rep, ctx, motion)
    for b in sizes:
      frames = torch.randint(20, motion.time_step_total - 40, (b,), device="cuda")
      full = _states(motion, frames)
      rep_state, aux = rep.represent(full), rep.aux_state(full)
      act = torch.zeros(b, n, device="cuda")
      xi = torch.zeros(b, ctx.output_dim, device="cuda")
      with torch.no_grad():
        t_dyn = _sync_time(lambda: dyn(rep_state, act, aux, xi), 5, 30)
        imag.reset_from(full, xi, frames, act, torch.zeros(b, 10, 3 * n + 6, device="cuda"))

        def imagine_step():
          obs = imag.observations()
          imag.step(actor(obs["goal"], obs["history"]))

        t_im = _sync_time(imagine_step, 5, 20)
      out.append({"probe": "wm", "batch": b, "compile": comp, "dynamics_steps_per_s": b / t_dyn,
                  "imagination_steps_per_s": b / t_im, "dynamics_ms": t_dyn * 1e3, "imagination_step_ms": t_im * 1e3})
      print(json.dumps(out[-1]), flush=True)
    del dyn, actor, imag
    torch.cuda.empty_cache()
  return out


def update_probes(compile_flags: list[bool]) -> list[dict]:
  from g1_supermimic.runner.runner import apply_compile
  from g1_supermimic.scripts import probe

  torch.backends.cuda.matmul.allow_tf32 = True
  out = []
  for comp in compile_flags:
    orig_parts = probe._parts

    def parts_compiled(device, _orig=orig_parts):
      rep, ctx, motion, default, n = _orig(device)
      if comp:
        rep.fk.forward = torch.compile(rep.fk.forward)
      return rep, ctx, motion, default, n

    probe._parts = parts_compiled
    orig_dyn_init = probe.Dynamics.__init__ if comp else None
    if comp:  # compile the dynamics MLP too, as in training
      def dyn_init(self, *a, _orig=probe.Dynamics.__init__, **k):
        _orig(self, *a, **k)
        self.mlp.forward = torch.compile(self.mlp.forward)
      probe.Dynamics.__init__ = dyn_init
    try:
      wm = probe.probe_wm(2048, True)
      pol = probe.probe_policy(1024, True)
    finally:
      probe._parts = orig_parts
      if comp:
        probe.Dynamics.__init__ = orig_dyn_init
    for r in (wm, pol):
      r["compile"] = comp
      print(json.dumps(r), flush=True)
      out.append(r)
    torch.cuda.empty_cache()
  del apply_compile
  return out


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("--sim-only", type=int, default=None)
  p.add_argument("--sizes", type=int, nargs="*", default=[512, 1024, 2048, 4096, 8192])
  p.add_argument("--wm-extra", type=int, nargs="*", default=[16384, 32768])
  p.add_argument("--out", default=None)
  args = p.parse_args()
  if args.sim_only:
    print(json.dumps(sim_probe(args.sim_only)), flush=True)
    return
  results = []
  for n in args.sizes:
    r = subprocess.run([sys.executable, "-m", "g1_supermimic.scripts.throughput", "--sim-only", str(n)],
                       capture_output=True, text=True)
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith('{"probe": "sim"')]
    res = json.loads(lines[-1]) if lines else {"probe": "sim", "num_envs": n, "error": r.stderr[-400:]}
    print(json.dumps(res), flush=True)
    results.append(res)
  results += wm_probes(args.sizes + args.wm_extra, [False, True])
  results += update_probes([False, True])
  if args.out:
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
  main()
