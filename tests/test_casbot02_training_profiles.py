import json
import sys

import numpy as np
import pytest
from mjlab.entity import Entity

from ufo.envs.config import make_mjlab_ufo_env_cfg, resolve_task_config
from ufo.tools.robot_config import builtin_robot_config
from ufo.train import build_mjlab_config, launch, parse_args


def _config(robot="casbot02", profile=None):
    return build_mjlab_config(
        robot_config=builtin_robot_config(robot), training_profile=profile, device="cpu",
        num_envs=2, num_env_steps=32, seed=4728, use_wandb=False,
        work_dir="/tmp/casbot02-profile-test", wandb_run_name=None,
    )


@pytest.mark.parametrize(("profile", "work_dir"), [
    ("g1", "runs/casbot02_fb_g1_lie30"),
    ("rp1", "runs/casbot02_fb_rp1_lie0"),
    ("g1_release", "runs/casbot02_fb_g1_release_lie30"),
])
def test_registered_runs_select_separate_directories(monkeypatch, profile, work_dir):
    monkeypatch.setattr(sys, "argv", ["train", "--robot", "casbot02", "--training-profile", profile])
    args = parse_args()
    assert args.training_profile == profile
    assert args.work_dir == work_dir


def test_g1_profile_matches_existing_casbot02_training():
    original = _config()
    profile = _config(profile="g1")
    task = resolve_task_config(profile.env, 2)
    assert task == resolve_task_config(original.env, 2)
    assert task.lie_down_init and task.lie_down_init_prob == 0.3
    assert profile.agent == original.agent
    motors = profile.env.robot_training["actuator"]["joints"]
    assert len(motors) == 27
    assert all(motor["friction"] == 0.0 for motor in motors.values())


def test_g1_release_uses_published_fb_weights_and_casbot02_motors():
    base = _config(profile="g1")
    release = _config(profile="g1_release")
    assert release.env.mjcf_path == base.env.mjcf_path
    assert release.env.motion_data_path == base.env.motion_data_path
    assert release.env.robot_training == base.env.robot_training
    assert release.agent.model == base.agent.model
    assert release.agent.train == base.agent.train.model_copy(update={"use_bf16_amp": True})
    assert release.tags["training_profile"] == "g1_release"
    assert release.agent.aux_rewards == [
        "penalty_torques", "penalty_action_rate", "limits_dof_pos", "limits_torque",
        "penalty_body_impact", "penalty_feet_ori", "penalty_ankle_roll", "penalty_slippage", "feet_stumble",
    ]
    assert release.agent.aux_rewards_scaling == {
        **base.agent.aux_rewards_scaling, "penalty_slippage": -4.0,
        "penalty_undesired_contact": 0.0, "penalty_body_impact": -1.0, "feet_stumble": -2.0,
    }
    task = resolve_task_config(release.env, 2)
    assert task.rewards.set_reward == "pbfm"
    assert task.rewards.reward_scales.penalty_body_impact == -1.0
    assert task.rewards.reward_scales.feet_stumble == -2.0
    assert task.rewards.reward_scales.penalty_slippage == -4.0
    assert task.rewards.reward_scales.penalty_undesired_contact == 0.0
    assert set(task.rewards.reward_penalty_reward_names) == set(release.agent.aux_rewards)
    assert task.lie_down_init and task.lie_down_init_prob == 0.3
    dr = task.domain_rand
    assert dr.base_com_body == "waist_yaw_link"
    assert dr.link_mass_pseudo_inertia and dr.link_mass_range == [0.9, 1.1]
    assert dr.randomize_pd_gain and dr.pd_gain_reset
    assert dr.kp_range == dr.kd_range == [0.75, 1.25]
    assert dr.randomize_torque_rfi and dr.rfi_lim == 0.1 and not dr.randomize_rfi_lim
    assert dr.randomize_ctrl_delay and dr.ctrl_delay_step_range == [0, 2]


@pytest.mark.parametrize(("saved", "requested"), [("g1", "rp1"), ("g1", "g1_release"), ("rp1", "g1_release")])
def test_cannot_resume_other_profiles_checkpoint(tmp_path, monkeypatch, saved, requested):
    data = tmp_path / "motions.pkl"
    data.touch()
    (tmp_path / "config.json").write_text(json.dumps({"tags": {"training_profile": saved}}))
    monkeypatch.setattr(sys, "argv", [
        "train", "--robot", "casbot02", "--training-profile", requested,
        "--data-path", str(data), "--work-dir", str(tmp_path),
    ])
    monkeypatch.setattr("ufo.train.run_train", lambda *_: pytest.fail("mixed training profiles"))
    with pytest.raises(ValueError, match="different training profile"):
        launch(parse_args())


def test_rp1_profile_maps_rewards_randomization_and_preserves_casbot02_actuators(tmp_path, monkeypatch):
    ref = _config(robot="rp1")
    monkeypatch.chdir(tmp_path)
    cfg = _config(profile="rp1")
    env = cfg.env
    task = resolve_task_config(env, 2)
    rp1 = resolve_task_config(ref.env, 2)
    original = _config()
    assert task.rewards == rp1.rewards
    assert cfg.agent.aux_rewards == ref.agent.aux_rewards
    assert cfg.agent.aux_rewards_scaling == ref.agent.aux_rewards_scaling
    assert not task.lie_down_init and task.lie_down_init_prob == 0.0
    assert env.motion_data_path == original.env.motion_data_path
    assert env.mjcf_path == original.env.mjcf_path
    base = resolve_task_config(original.env, 2)
    assert task.robot.control == base.robot.control
    assert task.obs == base.obs
    assert cfg.agent.train.reg_coeff_aux == ref.agent.train.reg_coeff_aux
    assert cfg.agent.train.reg_coeff == ref.agent.train.reg_coeff
    assert cfg.agent.train.use_bf16_amp == original.agent.train.use_bf16_amp

    scene = make_mjlab_ufo_env_cfg(
        task, num_envs=2, seed=4728, mjcf_path=env.mjcf_path, auto_reset=False,
        robot_training=env.robot_training,
    )
    robot = Entity(scene.scene.entities["robot"])
    model = robot.spec.compile()
    names = list(task.robot.dof_names)
    assert [model.joint(int(j)).name for j in model.actuator_trnid[:, 0]] == names
    motor_examples = ["leg_l1_joint", "leg_l3_joint", "upper_left_1_joint", "upper_left_3_joint"]
    indices = [names.index(j) for j in motor_examples]
    np.testing.assert_allclose(np.array(task.robot.rated_effort)[indices], [50, 40, 25, 12])
    np.testing.assert_allclose(np.array(task.robot.rated_velocity)[indices],
                               np.array([127, 107, 109, 75]) * (2 * np.pi / 60))
    motors = original.env.robot_training["actuator"]["joints"]
    np.testing.assert_allclose(model.actuator_gainprm[:, 0], [base.robot.control.stiffness[j] for j in names])
    np.testing.assert_allclose(model.actuator_biasprm[:, 2], [-base.robot.control.damping[j] for j in names])
    np.testing.assert_allclose(model.actuator_forcerange[:, 1], [motors[j]["effort_limit"] for j in names])
    dofs = model.jnt_dofadr[model.actuator_trnid[:, 0]]
    np.testing.assert_allclose(model.dof_armature[dofs], [motors[j]["armature"] for j in names])
    assert len(dofs) == 27
    np.testing.assert_allclose(model.dof_frictionloss[dofs], 0.01)
    np.testing.assert_allclose([scene.actions["actions"].scale[j] for j in names],
                               [0.25 * motors[j]["effort_limit"] / base.robot.control.stiffness[j] for j in names])
    assert [a.delay_max_lag for a in scene.scene.entities["robot"].articulation.actuators] == [2] * 27
    assert "normal_contact" in {sensor.name for sensor in scene.scene.sensors}
    for event in scene.events.values():
        if "asset_cfg" in event.params:
            event.params["asset_cfg"].resolve({"robot": robot})
    events = scene.events
    assert events["random_base_mass"].params["asset_cfg"].body_names == ["waist_yaw_link"]
    assert events["random_base_com"].params["asset_cfg"].body_names == ["waist_yaw_link"]
    limb_names = {name for name in robot.body_names if name.startswith(("left_", "right_"))}
    assert set(events["random_link_mass"].params["asset_cfg"].body_names) == limb_names
    assert len(limb_names) == 26
    assert set(events["random_pd_gain"].params["asset_cfg"].actuator_names) == set(names)
    dry_friction = events["random_joint_friction"]
    assert dry_friction.mode == "startup"
    assert set(dry_friction.params["asset_cfg"].joint_names) == set(names)
    assert dry_friction.params["operation"] == "scale"
    assert dry_friction.params["ranges"] == (0.8, 1.2)
    assert events["random_joint_armature"].params["ranges"] == (0.8, 1.2)
    assert events["random_geom_friction"].params["ranges"] == (0.3, 1.6)
