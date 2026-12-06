"""Check density scaling, independent COM offsets and lane-local PD draws on the release profile."""

import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv

from ufo.envs.config import make_mjlab_ufo_env_cfg, resolve_task_config
from ufo.tools.robot_config import builtin_robot_config
from ufo.train import build_mjlab_config


@pytest.mark.skipif(not torch.cuda.is_available(), reason="checks live MJLab model fields on CUDA")
def test_release_density_com_and_pd_after_partial_resets(tmp_path):
    count = 4
    cfg = build_mjlab_config(
        robot_config=builtin_robot_config("casbot02"), training_profile="g1_release",
        device="cuda:0", num_envs=count, num_env_steps=32, seed=4728, use_wandb=False,
        work_dir=str(tmp_path), wandb_run_name=None,
    )
    task = resolve_task_config(cfg.env, count)
    scene = make_mjlab_ufo_env_cfg(
        task, num_envs=count, seed=4728, mjcf_path=cfg.env.mjcf_path,
        auto_reset=False, robot_training=cfg.env.robot_training,
    )
    env = ManagerBasedRlEnv(cfg=scene, device="cuda:0")
    try:
        env.reset()
        sim = env.sim
        robot = env.scene["robot"]
        ids = robot.indexing.body_ids.long()
        scale = sim.model.body_mass[:, ids] / sim.get_default_field("body_mass")[ids]
        assert ((scale >= 0.9 - 1e-5) & (scale <= 1.1 + 1e-5)).all()
        assert scale.std(dim=0).max() > 1e-3
        moments = sim.model.body_inertia[:, ids].sort(dim=-1).values
        nominal = sim.get_default_field("body_inertia")[ids].sort(dim=-1).values
        torch.testing.assert_close(moments, nominal * scale.unsqueeze(-1), rtol=1e-3, atol=2e-6)
        com_offset = sim.model.body_ipos[:, ids] - sim.get_default_field("body_ipos")[ids]
        torso = robot.body_names.index("waist_yaw_link")
        assert com_offset[:, torso].abs().max() <= 0.02 + 1e-6
        assert com_offset[:, torso].std(dim=0).max() > 1e-3
        assert com_offset[:, torch.arange(len(ids), device=env.device) != torso].abs().max() < 1e-5

        ctrl = robot.indexing.ctrl_ids.long()
        nominal_kp = sim.get_default_field("actuator_gainprm")[ctrl, 0]
        nominal_kd = -sim.get_default_field("actuator_biasprm")[ctrl, 2]
        reset = torch.tensor([1, 3], device=env.device)
        keep = torch.tensor([0, 2], device=env.device)
        for _ in range(8):
            before_kp = sim.model.actuator_gainprm[:, ctrl, 0].clone()
            before_kd = -sim.model.actuator_biasprm[:, ctrl, 2].clone()
            env.reset(env_ids=reset)
            kp = sim.model.actuator_gainprm[:, ctrl, 0]
            kd = -sim.model.actuator_biasprm[:, ctrl, 2]
            for after, before, default in ((kp, before_kp, nominal_kp), (kd, before_kd, nominal_kd)):
                torch.testing.assert_close(after[keep], before[keep], atol=0, rtol=0)
                assert (after[reset] != before[reset]).any()
                ratio = after / default
                assert ((ratio >= 0.75 - 1e-6) & (ratio <= 1.25 + 1e-6)).all()
        torch.testing.assert_close(sim.model.body_mass[:, ids], sim.get_default_field("body_mass")[ids] * scale)
    finally:
        env.close()
