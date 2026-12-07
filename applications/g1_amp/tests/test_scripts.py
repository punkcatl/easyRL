"""Run-setting resolution, config.json/run_args writing, and the LR schedule."""

import json
from pathlib import Path

import pytest
import torch

from g1_amp.scripts.common import resolve_run_settings

RESULTS = Path(__file__).resolve().parents[1] / "results"


def test_resolution_priority(tmp_path, capsys):
  ck = tmp_path / "model_10.pt"
  sd = {"cfg": {"variant": "paper"}, "run_args": {"experiment": "e1", "variant": "paper", "action_param": "mimickit"}}
  # no config.json -> checkpoint run_args
  assert resolve_run_settings(ck, sd) == {"experiment": "e1", "variant": "paper", "action_param": "mimickit"}
  # config.json wins over run_args; explicit override wins over both
  (tmp_path / "config.json").write_text(json.dumps({"experiment": "e2", "action_param": "mjlab"}))
  r = resolve_run_settings(ck, sd)
  assert r["experiment"] == "e2" and r["action_param"] == "mjlab" and r["variant"] == "paper"
  assert resolve_run_settings(ck, sd, experiment="e1")["experiment"] == "e1"
  # nothing stored -> legacy default with a warning
  (tmp_path / "config.json").write_text(json.dumps({"experiment": "e1"}))
  r = resolve_run_settings(ck, {"cfg": {"variant": "paper"}})
  assert r["action_param"] == "mjlab" and "WARNING" in capsys.readouterr().out


@pytest.mark.parametrize("run,expected", [
  ("e1_r1", "mjlab"), ("e1_r2", "mjlab"), ("e1_r3", "mimickit"), ("e2_r1", "mimickit"),
  ("e3_nogp", "mimickit"), ("e3_mimickit", "mimickit"), ("e3_noreplay", "mimickit"),
])
def test_existing_runs_resolve_correct_action_units(run, expected):
  cfg = RESULTS / run / "config.json"
  if not cfg.exists():
    pytest.skip(f"{run} not present")
  r = resolve_run_settings(RESULTS / run / "model_final.pt", {"cfg": {}})
  assert r["action_param"] == expected
  if run.startswith("e1"):
    agent = json.loads(cfg.read_text())["agent"]
    assert agent["w_G"] == 0.0 and agent["gamma"] == 0.95  # regenerated from the checkpoint cfg


def test_lr_schedule_linear_to_final_fraction():
  from tests.test_agent import FakeEnv, demo_sampler, small_cfg

  from g1_amp.agent.ppo_amp import AMPAgent

  torch.manual_seed(0)
  agent = AMPAgent(FakeEnv(), demo_sampler, small_cfg(lr_decay_iters=4, lr_final_frac=0.1))
  seen = []
  for _ in range(6):
    logs = agent.train_iteration()
    seen.append(logs["lr/factor"])
  assert seen == pytest.approx([1.0, 0.775, 0.55, 0.325, 0.1, 0.1])
  c = agent.cfg
  assert agent.actor_opt.param_groups[0]["lr"] == pytest.approx(0.1 * c.actor_lr)
  assert agent.disc_opt.param_groups[0]["lr"] == pytest.approx(0.1 * c.disc_lr)
  assert agent.critic_opt.param_groups[0]["lr"] == pytest.approx(0.1 * c.critic_lr)
  constant = AMPAgent(FakeEnv(), demo_sampler, small_cfg())
  constant.train_iteration()
  assert constant.lr_factor() == 1.0


NPZ = (Path.home() / "Desktop/myRL/data/lafan1_g1/npz/walk1_subject5.npz")


@pytest.mark.slow
@pytest.mark.skipif(not NPZ.exists(), reason="converted data missing")
def test_train_writes_config_after_overrides_and_run_args(tmp_path, monkeypatch):
  """Regression: config.json must contain the agent values *after* apply_experiment()."""
  from g1_amp.scripts import train

  monkeypatch.setattr(train, "RESULTS", tmp_path)
  args = train.TrainArgs(experiment="e1", run_name="cfgtest", smoke=True, tensorboard=False)
  train.main(args)
  out = tmp_path / "cfgtest"
  agent = json.loads((out / "config.json").read_text())["agent"]
  assert agent["w_G"] == 0.0 and agent["w_S"] == 1.0 and agent["gamma"] == 0.95
  sd = torch.load(out / "model_final.pt", weights_only=False)
  assert sd["run_args"] == {"experiment": "e1", "variant": "paper", "action_param": "mimickit", "seed": 0, "num_envs": 4}
  assert resolve_run_settings(out / "model_final.pt", sd)["action_param"] == "mimickit"
