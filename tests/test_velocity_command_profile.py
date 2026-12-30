"""Verify the 5% independent command profile without launching training."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from ufo.train import AMP8_DATA, KINORA_DATA, build_mjlab_config, launch, parse_args

PROFILE = "rp1_velocity_amp_command"
BASELINE = "rp1_velocity_amp"


def _build(profile):
    return build_mjlab_config(
        training_profile=profile,
        device="cpu",
        work_dir="unused",
        num_envs=1024,
        num_env_steps=384_000_000,
        seed=52,
        distributed_world_size=8,
        use_wandb=False,
        wandb_run_name=None,
    )


def test_command_only_changes_nonexpert_allocation_and_run_identity():
    baseline = _build(BASELINE)
    cfg = _build(PROFILE)
    train = cfg.agent.train
    assert train.rollout_expert_trajectories and train.rollout_expert_trajectories_percentage == 0.5
    assert train.command_rollout.percentage == 0.05
    assert train.command_rollout.resample_steps == 100
    assert cfg.env.motion_data_path == [KINORA_DATA, AMP8_DATA]
    assert cfg.env.data_mix_weights == [0.9, 0.1]
    assert cfg.agent.model.velocity_context
    actual = cfg.model_dump()
    assert actual["agent"]["train"].pop("command_rollout") == train.command_rollout.model_dump()
    expected = baseline.model_dump()
    expected["tags"]["training_profile"] = PROFILE
    expected["wandb_run_name"] = f"casbot02_fb_{PROFILE}"
    assert actual == expected
    assert _build(BASELINE) == baseline
    assert "command_rollout" not in _build("rp1_velocity").model_dump()["agent"]["train"]


def test_eight_gpu_launcher_and_defaults(monkeypatch, tmp_path):
    root = Path(__file__).resolve().parents[1]
    for name in ("run_train.sh", "scripts/train_casbot02_profile.sh"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / name, tmp_path / name)
    # Exercise both launch scripts with a harmless interpreter that only prints argv.
    python = tmp_path / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text('#!/bin/bash\nprintf "%s\\n" "$CUDA_VISIBLE_DEVICES" "$@"\n')
    python.chmod(0o755)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", UFO_CACHE_DIR=str(tmp_path / "cache"))
    out = subprocess.check_output(["bash", "scripts/train_casbot02_profile.sh", PROFILE], cwd=tmp_path, text=True, env=env)
    devices, module_flag, module, *argv = out.splitlines()
    assert (devices, module_flag, module) == ("0,1,2,3,4,5,6,7", "-m", "ufo.train")
    monkeypatch.setattr(sys, "argv", [module, *argv])
    args = parse_args()
    assert (args.training_profile, args.agent, args.gpu_ids) == (PROFILE, "fb", "all")
    assert args.work_dir == "runs/casbot02_fb_rp1_velocity_amp_command_384m_seed52"
    assert args.data_path == [KINORA_DATA, AMP8_DATA] and args.data_mix_weights == [0.9, 0.1]
    assert (args.num_envs, args.num_env_steps, args.seed, args.buffer_size) == (1024, 384_000_000, 52, 2_560_000)
    assert (args.update_z_every_step, args.checkpoint_every_steps) == (100, 16_384_000)


@pytest.mark.parametrize("extra", [
    ["--agent", "tech"],
    ["--data-path", KINORA_DATA],
    ["--data-path", AMP8_DATA, KINORA_DATA],
    ["--data-mix-weights", "0.45", "0.05", "0.45", "0.05"],
])
def test_command_rejects_incompatible_cli(monkeypatch, extra):
    monkeypatch.setattr(sys, "argv", ["train", "--training-profile", PROFILE, *extra])
    with pytest.raises(SystemExit):
        parse_args()


def test_command_cannot_reuse_baseline_directory(monkeypatch, tmp_path):
    paths = [tmp_path / "kinora.pkl", tmp_path / "amp.pkl"]
    for path in paths:
        path.touch()
    (tmp_path / "config.json").write_text(json.dumps({"tags": {"training_profile": BASELINE}}))
    monkeypatch.setattr(sys, "argv", [
        "train", "--training-profile", PROFILE, "--data-path", *map(str, paths), "--work-dir", str(tmp_path),
    ])
    args = parse_args()
    assert args.data_mix_weights == [0.9, 0.1]
    with pytest.raises(ValueError, match="different training profile"):
        launch(args)
