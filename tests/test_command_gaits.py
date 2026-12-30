"""Offline Scheme C preparation with the real Casbot02 FK and synthetic AMP8 clips."""

from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pytest
import torch

from ufo.envs.config import _default_joint_pos, resolve_task_config
from ufo.motion.library import MotionLib
from ufo.train import AMP8_DATA, build_mjlab_config
from ufo.training.command_gaits import GAIT_KEYS, GAIT_LENGTHS, GAIT_SPEEDS, prepare_command_gaits


def _env(tmp_path, *, real=False):
    cfg = build_mjlab_config(
        device="cpu", training_profile="rp1_velocity_amp", work_dir=str(tmp_path),
        num_envs=20, num_env_steps=384_000_000, seed=52, use_wandb=False, wandb_run_name=None,
    )
    task = resolve_task_config(cfg.env, 20)
    kinora = tmp_path / "kinora.pkl"
    joblib.dump({"ignored": {}}, kinora)
    nominal = _default_joint_pos(task)
    amp = Path(AMP8_DATA) if real else tmp_path / "amp.pkl"
    if not real:
        clips = {}
        n = 800
        t = np.arange(n) / 50
        for i, (key, speed, length) in enumerate(zip(GAIT_KEYS, GAIT_SPEEDS, GAIT_LENGTHS)):
            pos = np.tile(np.array([0., 0., 0.9]), (n, 1))
            yaw = np.zeros(n)
            if i < 6:
                pos[:, int(i >= 4)] = speed * t
            else:
                yaw = speed * t
            quat = np.c_[np.zeros((n, 2)), np.sin(yaw / 2), np.cos(yaw / 2)]
            q = np.tile(nominal.numpy(), (n, 1))
            q[:, 0] += .1 * np.sin(2 * np.pi * np.arange(n) / length)
            # Reverse clip order and put a seam inside forward1's blend region.
            for a, b in [(414, n), (0, 414)]:
                clips[f"amp_{key}_{a}"] = dict(
                    root_trans_offset=pos[a:b], root_quat=quat[a:b], dof_pos=q[a:b], fps=50,
                    joint_names=list(task.robot.dof_names),
                    metadata=dict(source_motion_key="amp_" + key, root_quat_order="xyzw",
                                  clip_start_frame=a, clip_end_frame=b, source_total_frames=n),
                )
        joblib.dump(clips, amp)
    task.robot.motion.motion_file = [str(kinora), str(amp)]
    task.robot.motion.step_dt = 0.02
    return SimpleNamespace(
        device="cpu", dt=0.02, config=task, _motion_lib=MotionLib(task.robot.motion, 20, "cpu"),
        default_dof_pos=nominal[None], gravity_vec=torch.tensor([[0., 0., -1.]]),
    )


def test_standing_fk_and_command_gait_phase(tmp_path):
    env = _env(tmp_path)
    priors = env._motion_lib._sampling_prob.clone()
    obs = prepare_command_gaits(env)
    torch.testing.assert_close(priors, env._motion_lib._sampling_prob)
    assert {k: tuple(v.shape) for k, v in obs.items()} == {
        "state": (511, 60), "privileged_state": (511, 448), "last_action": (511, 27),
    }
    assert not obs["last_action"].any()
    stand = torch.zeros(60)
    stand[56] = -1.
    torch.testing.assert_close(obs["state"][0], stand)
    assert obs["privileged_state"][0, 0] == pytest.approx(env.config.robot.init_state.pos[2])
    assert not obs["privileged_state"][0, -180:].any()
    starts = (143, 418, 573, 185, 348, 349, 300, 300)
    offsets = (0, 40, 39, 46, 13, 44, 2, 32)
    for block, length, first, offset in zip(obs["state"][1:].split(GAIT_LENGTHS), GAIT_LENGTHS, starts, offsets):
        angle = (np.arange(length) + first + offset) * (2 * np.pi / length)
        expected = torch.from_numpy(.1 * np.sin(angle)).float()
        torch.testing.assert_close(block[:, 0], expected)
        torch.testing.assert_close(block[:, 27], (expected.roll(-1) - expected.roll(1)) * 25, atol=3e-6, rtol=0)


def test_reject_wrong_amp8_data(tmp_path):
    env = _env(tmp_path)
    clip = env._motion_lib._motion_data_list[1]
    clip["fps"] = 100
    with pytest.raises(ValueError, match="50 Hz"):
        prepare_command_gaits(env)
    clip["fps"] = 50
    clip["metadata"]["clip_start_frame"] = 413
    with pytest.raises(ValueError, match="clip sequence"):
        prepare_command_gaits(env)
    clip["metadata"]["clip_start_frame"] = 414
    env._motion_lib._motion_data_list[2]["root_trans_offset"][:, 0] *= -1
    with pytest.raises(ValueError, match="stride speed mismatch"):
        prepare_command_gaits(env)
    env._motion_lib._motion_source_ids_np[:] = 0
    with pytest.raises(ValueError, match="missing amp_slow"):
        prepare_command_gaits(env)


@pytest.mark.skipif(not Path(AMP8_DATA).is_file(), reason="Local AMP8 PKL unavailable")
def test_local_amp8_gaits(tmp_path):
    obs = prepare_command_gaits(_env(tmp_path, real=True))
    for v in obs.values():
        assert v.shape[0] == 511 and v.dtype == torch.float32 and torch.isfinite(v).all()
