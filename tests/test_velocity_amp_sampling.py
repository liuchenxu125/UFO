"""Exercise the real reset and expert samplers without starting a simulator."""

from types import SimpleNamespace

import joblib
import numpy as np
import pytest
import torch

from ufo.agents.common.buffers.trajectory import get_idxs
from ufo.envs.config import _default_joint_pos, resolve_task_config
from ufo.motion.library import MotionLib
from ufo.train import build_mjlab_config
from ufo.training.trainer import EveryNStepsChecker, Trainer


def _trainer(tmp_path, profile, lazy, amp_frames=276):
    def clip(n):
        return dict(
            root_trans_offset=np.tile(np.array([0, 0, 0.88], dtype=np.float32), (n, 1)),
            pose_aa=np.zeros((n, 30, 3), dtype=np.float32),
            dof_pos=np.zeros((n, 27), dtype=np.float32),
            fps=50.0,
        )

    kinora, amp = tmp_path / "kinora.pkl", tmp_path / "amp.pkl"
    joblib.dump({f"k{i}": clip(500) for i in range(3)}, kinora)
    joblib.dump({"a0": clip(amp_frames), "a1": clip(419)}, amp)
    cfg = build_mjlab_config(
        device="cpu",
        training_profile=profile,
        agent="fb",
        work_dir=str(tmp_path),
        num_envs=4,
        num_env_steps=384_000_000,
        seed=52,
        use_wandb=False,
        wandb_run_name=None,
        data_path=[str(kinora), str(amp)],
        data_mix_weights=[0.9, 0.1],
        lazy_expert=lazy,
    )
    task = resolve_task_config(cfg.env, cfg.online_parallel_envs)
    task.robot.motion.step_dt = 0.02
    library = MotionLib(task.robot.motion, cfg.online_parallel_envs, device="cpu")
    core = SimpleNamespace(
        _motion_lib=library,
        config=task,
        dt=0.02,
        device="cpu",
        default_dof_pos=_default_joint_pos(task)[None],
        gravity_vec=torch.tensor([[0.0, 0.0, -1.0]]),
    )
    trainer = Trainer.__new__(Trainer)
    trainer.cfg = cfg
    trainer.train_env = SimpleNamespace(_env=core, reset=lambda **kw: ({}, {}))
    trainer.work_dir = tmp_path
    trainer.distributed_rank = 0
    trainer.distributed_world_size = 1
    trainer.agent = SimpleNamespace(device="cpu")
    trainer._checkpoint_status = {}
    trainer._checkpoint_local_time = 0
    trainer._optimizer_steps = 0
    trainer.priorization_eval_name = cfg.evaluations[0].name_in_logs
    return trainer


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("profile", ["rp1_velocity_amp", "rp1_velocity"])
def test_source_mix_before_and_after_tracking(tmp_path, profile, lazy):
    trainer = _trainer(tmp_path, profile, lazy)
    library = trainer.train_env._env._motion_lib
    buffers = trainer._prepare_replay_buffers()
    expert = buffers["expert"]
    expert._get_idxs = get_idxs
    mixed = profile == "rp1_velocity_amp"

    def check(values):
        kinora, amp = values[:3], values[3:]
        target = torch.cat([0.9 * kinora / kinora.sum(), 0.1 * amp / amp.sum()])
        torch.testing.assert_close(library._sampling_prob, target)
        torch.testing.assert_close(expert.priorities, target if mixed else values / values.sum())
        # Reuse the same sequence-length cache on both sides of the EMD update.
        torch.manual_seed(52)
        assert (library.sample_motions(10000) >= 3).float().mean().item() == pytest.approx(0.1, abs=0.02)
        for length in (8, 250):
            trials = expert._sample_indices(5000 * length, length).reshape(5000, length)
            is_amp = trials[:, 0] >= expert.start_idx[3, 0]
            assert is_amp.float().mean().item() == pytest.approx(expert.priorities[3:].sum().item(), abs=0.025)

    check(torch.ones(5))
    # Deliberately interleave the two sources in the evaluation results.
    emd = torch.tensor([0.2, 0.7, 1.0, 1.9, 3.0])
    metrics = {expert.file_names[i]: {"motion_id": i, "emd": emd[i].item()} for i in [4, 0, 3, 2, 1]}
    trainer.eval = lambda *args, **kw: {trainer.priorization_eval_name: metrics}
    trainer._evaluate_training(buffers, 0, 0, EveryNStepsChecker(0, 1))
    check(2 ** (1.5 * emd.clamp(0.5, 2.0)))


def test_short_motion_cannot_silently_change_rollout_split(tmp_path):
    trainer = _trainer(tmp_path, "rp1_velocity_amp", lazy=True, amp_frames=200)
    with pytest.raises(ValueError, match="251 expert states"):
        trainer._prepare_replay_buffers()
