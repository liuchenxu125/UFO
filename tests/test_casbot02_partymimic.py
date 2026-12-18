"""Casbot02 conversion and on-demand expert sampling at both FB sequence lengths."""

import sys
from types import SimpleNamespace

import joblib
import numpy as np
import pytest
import torch

from ufo.agents.common.buffers.trajectory import get_idxs
from ufo.envs.config import _default_joint_pos, resolve_task_config
from ufo.motion.library import MotionLib
from ufo.motion.reference import load_expert_trajectories_from_motion_lib
from ufo.tools.casbot02_partymimic_import import convert, windows
from ufo.tools.robot_config import builtin_robot_config, load_robot_spec
from ufo.train import build_mjlab_config, parse_args


@pytest.mark.parametrize("count", [46, 249, 252, 499, 500, 501, 504, 750, 999, 1000, 1001, 13656])
def test_clip_coverage(count):
    parts = list(windows(count))
    assert [i for a, b in parts for i in range(a, b)] == list(range(count))
    assert all(10 <= b - a <= 500 for a, b in parts)
    if count >= 252 * len(parts):
        assert min(b - a for a, b in parts) >= 252


def test_partymimic_expert_equivalence(tmp_path, monkeypatch):
    config = builtin_robot_config("casbot02")
    spec = load_robot_spec(config)
    source = tmp_path / "test.pt"
    dest = tmp_path / "test.pkl"
    ref = torch.zeros(546, 67, dtype=torch.float16)
    ref[:, 2] = 0.8
    ref[:, 3] = 1
    ref[:, 7] = torch.arange(546) / 1000
    ref[:, 40] = 0.05
    ref[500:, 0] = 12.0
    torch.save(dict(format="supermimic.compact.v1", robot="casbot02", root_body="base_link", fps=50,
                    joint_names=list(spec.control_joint_names), ref=ref, names=["long", "短动作"],
                    starts=[0, 500], lengths=[500, 46]), source)
    convert(source, dest, config)
    data = joblib.load(dest)
    assert list(data) == ["long__clip000", "短动作__clip000"]
    np.testing.assert_equal(data["long__clip000"]["root_quat"][0], [0., 0., 0., 1.])
    np.testing.assert_equal(data["短动作__clip000"]["dof_vel"], ref[500:, 40:].float().numpy())
    with pytest.raises(FileExistsError):
        convert(source, dest, config)

    monkeypatch.setattr(sys, "argv", ["train", "--robot", "casbot02", "--training-profile", "rp1_half_penalty",
                                      "--lazy-expert", "--buffer-size", "1280000", "--data-path", str(dest)])
    args = parse_args()
    assert args.lazy_expert and args.update_z_every_step == 10
    cfg = build_mjlab_config(
        device="cpu", work_dir=str(tmp_path), num_envs=2, num_env_steps=args.num_env_steps,
        seed=args.seed, use_wandb=False, wandb_run_name=None, training_profile=args.training_profile,
        data_path=str(dest), lazy_expert=args.lazy_expert, buffer_size=args.buffer_size,
    )
    assert cfg.lazy_expert and cfg.buffer_size == 1_280_000
    task = resolve_task_config(cfg.env, 2)
    library = MotionLib(task.robot.motion, 2, "cpu")
    env = SimpleNamespace(_motion_lib=library, device="cpu", dt=0.02, config=task,
                          default_dof_pos=_default_joint_pos(task)[None], gravity_vec=torch.tensor([[0., 0., -1.]]))
    cached = load_expert_trajectories_from_motion_lib(env, cfg.agent)
    lazy = load_expert_trajectories_from_motion_lib(env, cfg.agent, lazy=True)
    assert cached.motion_ids == lazy.motion_ids and cached.file_names == lazy.file_names
    assert not hasattr(lazy, "storage")
    assert len(cached) == len(lazy)
    torch.testing.assert_close(cached.lengths, lazy.lengths)
    lazy._get_idxs = cached._get_idxs = get_idxs
    for size, length, weights in [(1024, 8, [1., 1.]), (1024, 8, [0., 1.]), (16500, 250, [1., 1.])]:
        for buffer in (cached, lazy):
            buffer.update_priorities(torch.tensor(weights), torch.arange(2))
        torch.manual_seed(52)
        expected = cached.sample(size, length)
        torch.manual_seed(52)
        actual = lazy.sample(size, length)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
