"""Kinora/AMP8 profile isolation, command-line defaults, and launcher pass-through."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from ufo.envs.config import resolve_task_config
from ufo.train import build_mjlab_config, launch, parse_args

KINORA = "ufo/data/lafan_casbot02_50hz_10s.pkl"
AMP8 = "ufo/data/casbot02_amp8_50hz_train.pkl"
PROFILE = "rp1_velocity_amp"


def _cli(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["train", "--training-profile", PROFILE, *args])
    return parse_args()


def _build(profile=PROFILE, **kwargs):
    return build_mjlab_config(
        device="cpu",
        work_dir="unused",
        training_profile=profile,
        num_envs=1024,
        num_env_steps=384_000_000,
        seed=52,
        use_wandb=False,
        wandb_run_name=None,
        distributed_world_size=8,
        **kwargs,
    )


def test_amp8_changes_only_sources_and_run_identity(monkeypatch):
    args = _cli(monkeypatch)
    assert args.work_dir == "runs/casbot02_fb_rp1_velocity_amp_384m_seed52"
    assert args.data_path == [KINORA, AMP8] and args.data_mix_weights == [0.9, 0.1]
    assert (args.num_envs, args.seed, args.num_env_steps, args.buffer_size) == (1024, 52, 384_000_000, 2_560_000)
    assert (args.update_z_every_step, args.checkpoint_every_steps) == (100, 16_384_000)
    baseline = _build("rp1_velocity")
    cfg = _build()
    assert cfg.agent.model.velocity_context
    assert cfg == _build(data_path=args.data_path, data_mix_weights=args.data_mix_weights)
    expected = baseline.model_dump()
    expected["tags"]["training_profile"] = PROFILE
    expected["wandb_run_name"] = "casbot02_fb_rp1_velocity_amp"
    expected["env"].update(motion_data_path=[KINORA, AMP8], data_mix_weights=[0.9, 0.1])
    assert cfg.model_dump() == expected
    task = resolve_task_config(cfg.env, cfg.online_parallel_envs)
    assert list(task.robot.motion.motion_file) == [KINORA, AMP8]
    assert list(task.robot.motion.motion_file_weights) == [0.9, 0.1]
    assert _build("rp1_velocity") == baseline
    assert baseline.env.motion_data_path == KINORA and baseline.env.data_mix_weights is None


def test_amp8_explicit_paths_keep_the_mix(monkeypatch, tmp_path):
    paths = [str(tmp_path / name) for name in ("base.pkl", "extra.pkl")]
    for weights in ([], ["--data-mix-weights", "90", "10"]):
        args = _cli(monkeypatch, "--data-path", *paths, *weights)
        assert args.data_path == paths and args.data_mix_weights == [0.9, 0.1]
    cfg = _build(data_path=paths)
    assert cfg.env.motion_data_path == paths and cfg.env.data_mix_weights == [0.9, 0.1]
    other = _build("rp1_velocity", data_path=paths[0])
    assert other.env.motion_data_path == paths[0] and other.env.data_mix_weights is None


@pytest.mark.parametrize(
    "options",
    [
        ["--agent", "tech"],
        ["--data-path", KINORA],
        ["--data-path", KINORA, KINORA],
        ["--data-path", AMP8, KINORA],
        ["--data-mix-weights", "0.5", "0.5"],
    ],
)
def test_amp8_rejects_incompatible_cli(monkeypatch, options):
    with pytest.raises(SystemExit):
        _cli(monkeypatch, *options)


def test_amp8_rejects_incompatible_direct_config():
    with pytest.raises(ValueError, match="requires --agent fb"):
        _build(agent="tech")
    with pytest.raises(ValueError, match="requires two"):
        _build(data_path=KINORA)
    with pytest.raises(ValueError, match="90% Kinora"):
        _build(data_mix_weights=[0.4, 0.6])


def test_missing_amp8_fails_before_creating_workdir(monkeypatch, tmp_path):
    base = tmp_path / "base.pkl"
    base.touch()
    run = tmp_path / "run"
    args = _cli(monkeypatch, "--data-path", str(base), str(tmp_path / "amp8.pkl"), "--work-dir", str(run))
    with pytest.raises(FileNotFoundError, match=r"AMP8 motion PKL: .*amp8\.pkl"):
        launch(args)
    assert not run.exists()


def test_shell_profile_uses_both_presets(monkeypatch, tmp_path):
    # Exercise the real script chain with a stand-in interpreter that prints argv only.
    root = Path(__file__).resolve().parents[1]
    for name in ("run_train.sh", "scripts/train_casbot02_profile.sh"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / name, tmp_path / name)
    python = tmp_path / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text('#!/bin/bash\nprintf "%s\\n" "$CUDA_VISIBLE_DEVICES" "$@"\n')
    python.chmod(0o755)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", UFO_CACHE_DIR=str(tmp_path / "cache"))
    for profile, paths in ((PROFILE, [KINORA, AMP8]), ("rp1_velocity", KINORA)):
        out = subprocess.check_output(["bash", "scripts/train_casbot02_profile.sh", profile], text=True, env=env, cwd=tmp_path)
        devices, module_flag, module, *argv = out.splitlines()
        assert (devices, module_flag, module) == ("0,1,2,3,4,5,6,7", "-m", "ufo.train")
        monkeypatch.setattr(sys, "argv", [module, *argv])
        args = parse_args()
        assert args.training_profile == profile and args.gpu_ids == "all"
        assert args.data_path == paths and args.buffer_size == 2_560_000
