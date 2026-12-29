import json
import sys

import mujoco
import numpy as np
import pytest
from mjlab.entity import Entity
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.scene import Scene
from omegaconf import OmegaConf

from ufo.envs.actuators import RoboPartyActuatorCfg
from ufo.envs.config import make_mjlab_ufo_env_cfg, resolve_task_config
from ufo.tools.robot_config import builtin_robot_config
from ufo.train import build_mjlab_config, launch, parse_args

COLLISION_COUNT = 31  # 17 non-foot geoms and 14 sole capsules.


def _config(robot="casbot02", profile=None):
    return build_mjlab_config(
        robot_config=builtin_robot_config(robot), training_profile=profile, device="cpu",
        num_envs=2, num_env_steps=32, seed=4728, use_wandb=False,
        work_dir="/tmp/casbot02-profile-test", wandb_run_name=None,
    )


@pytest.mark.parametrize(("profile", "work_dir"), [
    ("g1", "runs/casbot02_fb_g1_lie30"),
    ("rp1", "runs/casbot02_fb_rp1_lie0_384m_seed52"),
    ("g1_release", "runs/casbot02_fb_g1_release_lie30"),
    ("rpo", "runs/casbot02_fb_rpo_lie0"),
])
def test_registered_runs_select_separate_directories(monkeypatch, profile, work_dir):
    monkeypatch.setattr(sys, "argv", ["train", "--robot", "casbot02", "--training-profile", profile])
    args = parse_args()
    assert args.training_profile == profile
    assert args.work_dir == work_dir


@pytest.mark.parametrize(("profile", "weights", "soft_limit"), [
    ("rp1_half_penalty", {"penalty_action_rate": -0.1, "action_jerk_l2": -0.01, "joint_acc_l2": -2.5e-7}, 0.90),
    ("rp1_half_action_rate", {"penalty_action_rate": -0.1}, 0.95),
])
def test_rp1_half_penalty_changes_only_selected_z10_rewards(monkeypatch, profile, weights, soft_limit):
    monkeypatch.setattr(sys, "argv", ["train", "--robot", "casbot02", "--training-profile", profile])
    args = parse_args()
    assert args.work_dir == f"runs/casbot02_fb_{profile}_z10_384m_seed52"
    assert (args.seed, args.num_env_steps, args.update_z_every_step) == (52, 384_000_000, 10)
    baseline = _config(profile="rp1")
    experiment = _config(profile=profile)
    assert experiment.agent.train.update_z_every_step == 10
    assert "velocity_feedforward" not in experiment.env.robot_training["actuator"]
    expected = baseline.model_dump()
    expected["agent"]["train"]["update_z_every_step"] = 10
    expected["tags"]["training_profile"] = profile
    expected["wandb_run_name"] = f"casbot02_fb_{profile}"
    limits = expected["env"]["task_overrides"]["rewards"]["reward_limit"]
    assert limits["soft_dof_pos_limit"] == 0.90
    limits["soft_dof_pos_limit"] = soft_limit
    for scales in (expected["agent"]["aux_rewards_scaling"],
                   expected["env"]["task_overrides"]["rewards"]["reward_scales"]):
        assert (scales["penalty_action_rate"], scales["action_jerk_l2"]) == (-0.2, -0.02)
        assert scales["joint_acc_l2"] == -5e-7
        scales.update(weights)
    assert experiment.model_dump() == expected
    task = resolve_task_config(experiment.env, 2)
    assert task.rewards.reward_limit.soft_dof_pos_limit == soft_limit
    for name in experiment.agent.aux_rewards:
        assert task.rewards.reward_scales[name] == experiment.agent.aux_rewards_scaling[name]
    assert _config(profile="rp1") == baseline


def test_kinora_half_mass_preserves_original_half_action_run(monkeypatch):
    profile = "rp1_half_action_rate_half_mass"
    monkeypatch.setattr(sys, "argv", ["train", "--robot", "casbot02", "--training-profile", profile])
    args = parse_args()
    assert args.work_dir == f"runs/casbot02_fb_{profile}_z10_384m_seed52"
    assert (args.seed, args.num_env_steps, args.update_z_every_step) == (52, 384_000_000, 10)

    baseline = _config(profile="rp1_half_action_rate")
    expected = baseline.model_dump()
    expected["tags"]["training_profile"] = profile
    expected["wandb_run_name"] = f"casbot02_fb_{profile}"
    task = expected["env"]["task_overrides"]
    # The original half-action checkpoint used 0.90 before the soft95 experiment.
    task["rewards"]["reward_limit"]["soft_dof_pos_limit"] = 0.90
    dr = task["domain_rand"]
    assert dr["link_mass_range"] == [0.8, 1.2]
    assert dr["base_mass_range"] == [-2.0, 2.0]
    dr.update(link_mass_range=[0.9, 1.1], base_mass_range=[-1.0, 1.0])
    experiment = _config(profile=profile)
    assert experiment.model_dump() == expected
    assert _config(profile="rp1_half_action_rate") == baseline

    env = experiment.env
    cfg = resolve_task_config(env, 2)
    assert cfg.domain_rand.mass_scale_inertia
    scene = make_mjlab_ufo_env_cfg(cfg, num_envs=2, seed=52, mjcf_path=env.mjcf_path,
                                   auto_reset=False, robot_training=env.robot_training)
    robot = Entity(scene.scene.entities["robot"])
    limbs = {name for name in robot.body_names if name.startswith(("left_", "right_"))}
    assert len(limbs) == 26
    for key, operation, ranges, bodies in (
        ("random_link_mass", "scale", (0.9, 1.1), limbs),
        ("random_base_mass", "add", (-1.0, 1.0), {"waist_yaw_link"}),
    ):
        event = scene.events[key]
        assert event.mode == "startup"
        assert event.params["operation"] == operation
        assert event.params["ranges"] == ranges
        asset = event.params["asset_cfg"]
        asset.resolve({"robot": robot})
        assert set(asset.body_names) == bodies


def test_casbot02_kneecaps_share_shin_links_and_extend_along_local_y():
    model = mujoco.MjModel.from_xml_path(_config().env.mjcf_path)
    collision = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    assert len(np.unique(model.geom_bodyid[collision])) == 17  # 15 non-foot links and 2 feet.
    for side in ("left", "right"):
        knee = model.body(f"{side}_leg_knee_pitch_link")
        ids = np.flatnonzero(collision & (model.geom_bodyid == knee.id))
        assert {model.geom(i).name for i in ids} == {f"{side}_shin_collision", f"{side}_kneecap_collision"}
        cap = model.geom(f"{side}_kneecap_collision")
        assert cap.type[0] == mujoco.mjtGeom.mjGEOM_CAPSULE
        np.testing.assert_allclose(cap.size[:2], [0.023, 0.010])
        np.testing.assert_allclose(cap.pos, [0.055, 0, 0.004])
        axis = np.empty(3)
        mujoco.mju_rotVecQuat(axis, np.array([0., 0., 1.]), cap.quat)
        np.testing.assert_allclose(np.abs(axis), [0, 1, 0], atol=1e-12)


def test_casbot02_wrist_capsules_stop_at_the_wrist_end():
    model = mujoco.MjModel.from_xml_path(_config().env.mjcf_path)
    collision = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    for side in ("left", "right"):
        wrist = model.body(f"{side}_wrist_roll_link")
        cap = model.geom(f"{side}_hand_collision")
        assert np.flatnonzero(collision & (model.geom_bodyid == wrist.id)).tolist() == [cap.id]
        assert cap.type[0] == mujoco.mjtGeom.mjGEOM_CAPSULE
        np.testing.assert_allclose(cap.size[:2], [0.032, 0.0085])
        np.testing.assert_allclose(cap.pos[:2], 0.0)
        axis = np.empty(3)
        mujoco.mju_rotVecQuat(axis, np.array([0., 0., 1.]), cap.quat)
        assert cap.pos[2] - abs(axis[2]) * cap.size[1] - cap.size[0] == pytest.approx(-0.068)


def test_g1_profile_applies_collision_settings_and_physics_step_motor_delay():
    original = _config()
    profile = _config(profile="g1")
    env = type(profile.env).model_validate_json(profile.env.model_dump_json())
    task = resolve_task_config(env, 2)
    original_task = resolve_task_config(original.env, 2)
    assert task == OmegaConf.merge(original_task, {
        "domain_rand": {"friction_range": [0.3, 1.6]},
    })
    assert task.lie_down_init and task.lie_down_init_prob == 0.3
    assert profile.agent == original.agent
    assert env.robot_training == {
        **original.env.robot_training,
        "actuator": {**original.env.robot_training["actuator"], "min_delay": 0, "max_delay": 2},
    }

    xml_model = mujoco.MjModel.from_xml_path(env.mjcf_path)
    xml_collision = (xml_model.geom_contype != 0) | (xml_model.geom_conaffinity != 0)
    assert xml_collision.sum() == COLLISION_COUNT
    assert np.all(xml_model.geom_condim[xml_collision] == 4)
    np.testing.assert_array_equal(xml_model.geom_priority, xml_collision.astype(int))
    expected_friction = np.tile([0.9, 0.2, 0.2], (COLLISION_COUNT, 1))
    np.testing.assert_allclose(xml_model.geom_friction[xml_collision], expected_friction)

    scene = make_mjlab_ufo_env_cfg(task, num_envs=2, seed=4728, mjcf_path=env.mjcf_path,
                                   auto_reset=False, robot_training=env.robot_training)
    model = Scene(scene.scene, device="cpu").compile()
    floor = model.geom("terrain")
    assert floor.friction[0] == pytest.approx(1.0)
    assert floor.priority == 0
    assert floor.condim == 3
    robot_collision = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    robot_collision[floor.id] = False
    np.testing.assert_array_equal(model.geom_priority, robot_collision.astype(int))
    assert robot_collision.sum() == COLLISION_COUNT
    assert np.all(model.geom_condim[robot_collision] == 4)
    np.testing.assert_allclose(model.geom_friction[robot_collision], expected_friction)
    sole_shapes = []
    for side in ("left", "right"):
        ankle = model.body(f"robot/{side}_leg_ankle_roll_link")
        foot_geoms = np.flatnonzero(robot_collision & (model.geom_bodyid == ankle.id))
        assert {model.geom(i).name for i in foot_geoms} == {f"robot/{side}_foot{i}_collision" for i in range(1, 8)}
        assert np.all(model.geom_type[foot_geoms] == mujoco.mjtGeom.mjGEOM_CAPSULE)
        np.testing.assert_allclose(model.geom_size[foot_geoms, 0], 0.01)
        assert np.min(model.geom_pos[foot_geoms, 2] - model.geom_size[foot_geoms, 0]) == pytest.approx(-0.0648)
        foot_geoms = foot_geoms[np.argsort(model.geom_pos[foot_geoms, 1])]
        centers = model.geom_pos[foot_geoms]
        sizes = model.geom_size[foot_geoms]
        np.testing.assert_allclose(centers, centers[::-1] * [1, -1, 1], atol=1e-12)
        np.testing.assert_allclose(sizes, sizes[::-1])
        sole_shapes.append(np.column_stack((centers, sizes)))
    np.testing.assert_allclose(sole_shapes[0], sole_shapes[1])
    assert scene.events["random_geom_friction"].params["ranges"] == (0.3, 1.6)
    assert scene.events["random_geom_friction"].params["asset_cfg"].geom_names == ".*"
    assert "random_foot_friction" not in scene.events
    actuators = scene.scene.entities["robot"].articulation.actuators
    assert len(actuators) == 27
    assert {(a.delay_min_lag, a.delay_max_lag) for a in actuators} == {(0, 2)}
    assert scene.sim.mujoco.timestep == pytest.approx(0.005)


def test_g1_release_uses_published_fb_weights_and_casbot02_motors():
    base = _config()
    release = _config(profile="g1_release")
    rp1_actuator = _config(profile="rp1").env.robot_training["actuator"]
    rp1_delay = {key: rp1_actuator[key] for key in ("min_delay", "max_delay")}
    assert release.env.mjcf_path == base.env.mjcf_path
    assert release.env.motion_data_path == base.env.motion_data_path
    assert release.env.robot_training == {
        **base.env.robot_training,
        "actuator": {**base.env.robot_training["actuator"], **rp1_delay},
    }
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
    assert task.ground_sliding_friction is None
    assert task.robot_collision_priority is None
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
    assert dr.kp_range == dr.kd_range == [0.85, 1.15]
    assert not dr.randomize_torque_rfi and not dr.randomize_rfi_lim
    assert not dr.randomize_ctrl_delay

    scene = make_mjlab_ufo_env_cfg(
        task, num_envs=2, seed=4728, mjcf_path=release.env.mjcf_path,
        auto_reset=False, robot_training=release.env.robot_training,
    )
    actuators = scene.scene.entities["robot"].articulation.actuators
    assert len(actuators) == 27
    delay_ranges = {(a.delay_min_lag, a.delay_max_lag) for a in actuators}
    assert delay_ranges == {(rp1_delay["min_delay"], rp1_delay["max_delay"])}
    assert scene.sim.mujoco.timestep == pytest.approx(0.005)
    assert type(scene.actions["actions"]) is JointPositionActionCfg
    pd_event = scene.events["random_pd_gain"]
    assert pd_event.mode == "reset"
    assert pd_event.params["kp_range"] == pd_event.params["kd_range"] == (0.85, 1.15)
    friction_event = scene.events["random_geom_friction"]
    assert friction_event.mode == "startup"
    assert friction_event.params["ranges"] == (0.3, 1.6)
    assert friction_event.params["axes"] == [0]
    assert friction_event.params["asset_cfg"].geom_names == ".*"


@pytest.mark.parametrize(("saved", "requested"), [
    ("g1", "rp1"), ("g1", "g1_release"), ("rp1", "g1_release"),
    ("rp1", "rpo"), ("rpo", "g1_release"),
    ("rp1", "rp1_half_penalty"), ("rp1_ff", "rp1_half_penalty"),
    ("rp1_half_penalty", "rp1_half_action_rate"),
    ("rp1_half_action_rate", "rp1_half_action_rate_half_mass"),
])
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


def test_rp1_profile_maps_rewards_randomization_and_encos_dc_motors(tmp_path, monkeypatch):
    ref = _config(robot="rp1")
    monkeypatch.chdir(tmp_path)
    cfg = _config(profile="rp1")
    env = type(cfg.env).model_validate_json(cfg.env.model_dump_json())
    task = resolve_task_config(env, 2)
    rp1 = resolve_task_config(ref.env, 2)
    original = _config()
    assert task.rewards == rp1.rewards
    assert cfg.agent == ref.agent
    assert not task.lie_down_init and task.lie_down_init_prob == 0.0
    assert env.motion_data_path == original.env.motion_data_path
    assert env.mjcf_path == original.env.mjcf_path
    base = resolve_task_config(original.env, 2)
    action_fields = ("action_scale", "action_rescale", "action_clip_value", "normalize_action_to")
    assert task.robot.control == OmegaConf.merge(
        base.robot.control, {field: rp1.robot.control[field] for field in action_fields}
    )
    assert task.obs == base.obs
    for key in ("prioritization", "prioritization_mode", "prioritization_min_val", "prioritization_max_val",
                "prioritization_scale", "eval_at_start", "eval_every_steps", "log_every_steps"):
        assert getattr(cfg, key) == getattr(ref, key)

    scene = make_mjlab_ufo_env_cfg(
        task, num_envs=2, seed=4728, mjcf_path=env.mjcf_path, auto_reset=False,
        robot_training=env.robot_training,
    )
    robot = Entity(scene.scene.entities["robot"])
    model = robot.spec.compile()
    assert scene.sim.mujoco.tolerance == 1e-6
    collision = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    assert collision.sum() == COLLISION_COUNT
    np.testing.assert_allclose(model.geom_solref[collision], np.tile([0.01, 1.0], (COLLISION_COUNT, 1)))
    xml = mujoco.MjModel.from_xml_path(env.mjcf_path)
    for field in ("geom_contype", "geom_conaffinity", "geom_priority", "geom_condim", "geom_friction"):
        np.testing.assert_array_equal(getattr(model, field), getattr(xml, field))
    names = list(task.robot.dof_names)
    assert [model.joint(int(j)).name for j in model.actuator_trnid[:, 0]] == names
    motor_examples = ["leg_l1_joint", "leg_l3_joint", "upper_left_1_joint", "upper_left_3_joint"]
    indices = [names.index(j) for j in motor_examples]
    np.testing.assert_allclose(np.array(task.robot.rated_effort)[indices], [50, 40, 25, 12])
    np.testing.assert_allclose(np.array(task.robot.rated_velocity)[indices],
                               np.array([127, 107, 109, 75]) * (2 * np.pi / 60))
    motors = original.env.robot_training["actuator"]["joints"]
    actuators = scene.scene.entities["robot"].articulation.actuators
    assert model.nu == len(actuators) == len(names) == 27
    assert env.robot_training["actuator"]["model"] == "roboparty"
    assert env.robot_training["velocity_limits"] == list(task.robot.dof_vel_limit_list)
    # PD is applied by RoboPartyActuator before the MuJoCo torque motors.
    np.testing.assert_allclose(model.actuator_gainprm[:, 0], 1.0)
    np.testing.assert_allclose(model.actuator_biasprm[:, :3], 0.0)
    np.testing.assert_allclose(model.actuator_forcerange[:, 1], [motors[j]["effort_limit"] for j in names])
    dofs = model.jnt_dofadr[model.actuator_trnid[:, 0]]
    np.testing.assert_allclose(model.dof_armature[dofs], [motors[j]["armature"] for j in names])
    np.testing.assert_allclose(model.dof_frictionloss[dofs], 0.1)
    for i, (name, actuator) in enumerate(zip(names, actuators)):
        if name.startswith("upper_"):
            keep, limit = (9.739, 12.2) if name.split("_")[2] in ("1", "2", "4") else (4.922, 9.3)
            viscous = 0.01
        elif name.startswith(("leg_l1", "leg_r1", "leg_l2", "leg_r2", "leg_l4", "leg_r4")):
            keep, limit, viscous = 10.577, 14.0, 0.02
        else:
            keep, limit = 8.482, 12.566
            viscous = 0.01 if name.startswith(("leg_l5", "leg_r5", "leg_l6", "leg_r6")) else 0.02
        assert isinstance(actuator, RoboPartyActuatorCfg)
        assert (actuator.delay_min_lag, actuator.delay_max_lag) == (0, 2)
        assert actuator.stiffness == base.robot.control.stiffness[name]
        assert actuator.damping == base.robot.control.damping[name]
        assert actuator.effort_limit == motors[name]["effort_limit"]
        assert actuator.velocity_limit == task.robot.dof_vel_limit_list[i] == limit
        assert actuator.saturation_effort == pytest.approx(actuator.effort_limit / (1 - keep / limit))
        assert model.dof_damping[dofs[i]] == pytest.approx(viscous)
    assert task.robot.control.normalize_action_to == task.robot.control.action_clip_value == 8.0
    assert not task.robot.control.action_rescale
    assert scene.actions["actions"].use_default_offset
    assert scene.actions["actions"].scale == dict.fromkeys(names, 0.4)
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
    np.testing.assert_allclose(model.dof_frictionloss[dofs, None] * dry_friction.params["ranges"],
                               np.tile([0.08, 0.12], (27, 1)))
    assert events["random_joint_armature"].params["ranges"] == (0.8, 1.2)
    assert events["random_geom_friction"].params["ranges"] == (0.3, 1.6)


@pytest.mark.parametrize(("profile", "steps"), [("rp1", 384_000_000), ("rpo", 768_000_000)])
def test_casbot02_roboparty_profiles_use_official_schedule_unless_overridden(monkeypatch, profile, steps):
    monkeypatch.setattr(sys, "argv", ["train", "--training-profile", profile])
    args = parse_args()
    assert args.robot_config == builtin_robot_config("casbot02")
    assert args.data_path.endswith("ufo/data/casbot02_motion.pkl")
    assert (args.seed, args.num_env_steps, args.checkpoint_every_steps) == (52, steps, 16_384_000)
    assert args.buffer_size == 5_120_000
    monkeypatch.setattr(sys, "argv", ["train", "--training-profile", profile, "--seed", "9",
                                      "--num-env-steps", "8192", "--checkpoint-every-steps", "2048"])
    args = parse_args()
    assert (args.seed, args.num_env_steps, args.checkpoint_every_steps) == (9, 8192, 2048)


def test_casbot02_rpo_matches_official_fb_task_and_randomization():
    cfg = _config(profile="rpo")
    ref = _config(robot="rpo")
    task, official = (resolve_task_config(c.env, 2) for c in (cfg, ref))
    assert cfg.agent == ref.agent
    assert len(cfg.agent.aux_rewards) == 13
    for key in ("prioritization_scale", "eval_every_steps", "log_every_steps", "eval_at_start"):
        assert getattr(cfg, key) == getattr(ref, key)
    assert task.rewards == official.rewards
    assert task.obs.history_oldest_first and task.obs.noise_scales == official.obs.noise_scales
    assert not task.lie_down_init and task.lie_down_init_prob == 0
    assert task.domain_rand.base_com_body == task.robot.torso_name == "waist_yaw_link"
    assert {**task.domain_rand, "base_com_body": None} == dict(official.domain_rand)
    assert cfg.env.motion_data_path == _config().env.motion_data_path


def test_casbot02_rpo_compiles_rpo_contacts_and_encos_motors_from_snapshot():
    env = _config(profile="rpo").env
    env = type(env).model_validate_json(env.model_dump_json())
    task = resolve_task_config(env, 2)
    scene = make_mjlab_ufo_env_cfg(task, num_envs=2, seed=52, mjcf_path=env.mjcf_path,
                                   auto_reset=False, robot_training=env.robot_training)
    base = _config().env.robot_training
    for field in ("robot", "stiffness", "damping", "effort_limits", "velocity_limits", "default_joint_angles"):
        assert env.robot_training[field] == base[field]
    assert (task.robot.control.action_rescale, task.robot.control.normalize_action_to,
            task.robot.control.action_clip_value) == (False, 8., 8.)
    assert set(scene.actions["actions"].scale.values()) == {0.4}
    assert scene.sim.mujoco.iterations == 100
    assert scene.events["random_base_mass"].params["asset_cfg"].body_names == ("waist_yaw_link",)
    assert scene.events["random_joint_friction"].params["ranges"] == (0.8, 1.2)
    robot = Entity(scene.scene.entities["robot"])
    model = robot.spec.compile()
    actuators = scene.scene.entities["robot"].articulation.actuators
    assert all(isinstance(a, RoboPartyActuatorCfg) and (a.delay_min_lag, a.delay_max_lag) == (0, 4) for a in actuators)
    assert model.nu == len(actuators) == 27
    motors = env.robot_training["actuator"]["joints"]
    ankles = set(task.robot.left_ankle_dof_names + task.robot.right_ankle_dof_names)
    for name in task.robot.dof_names:
        dof = model.joint(name).dofadr.item()
        motor = motors[name]
        assert model.dof_armature[dof] == pytest.approx(base["actuator"]["joints"][name]["armature"])
        assert model.dof_frictionloss[dof] == pytest.approx(0.05 if name in ankles else 0.01)
        assert model.dof_damping[dof] == pytest.approx(0.01 if name in ankles or name.startswith("upper_") else 0.02)
        assert 0 < motor["keep_velocity"] == motor["rated_velocity"] < motor["velocity_limit"]
    collision = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    assert collision.sum() == COLLISION_COUNT
    assert np.all(model.geom_condim[collision] == 4) and np.all(model.geom_priority[collision] == 1)
    np.testing.assert_allclose(model.geom_friction[collision], np.tile([1., .005, .0001], (COLLISION_COUNT, 1)))
    np.testing.assert_allclose(model.geom_solref[collision], np.tile([.02, 1.], (COLLISION_COUNT, 1)))
