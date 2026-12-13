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
    assert xml_collision.sum() == 29
    assert np.all(xml_model.geom_condim[xml_collision] == 4)
    np.testing.assert_array_equal(xml_model.geom_priority, xml_collision.astype(int))
    np.testing.assert_allclose(xml_model.geom_friction[xml_collision], np.tile([0.9, 0.2, 0.2], (29, 1)))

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
    assert robot_collision.sum() == 29
    assert np.all(model.geom_condim[robot_collision] == 4)
    np.testing.assert_allclose(model.geom_friction[robot_collision], np.tile([0.9, 0.2, 0.2], (29, 1)))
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


def test_rp1_profile_maps_rewards_randomization_and_preserves_casbot02_actuators(tmp_path, monkeypatch):
    ref = _config(robot="rp1")
    monkeypatch.chdir(tmp_path)
    cfg = _config(profile="rp1")
    env = cfg.env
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
    assert collision.sum() == 29
    np.testing.assert_allclose(model.geom_solref[collision], np.tile([0.01, 1.0], (29, 1)))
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
    np.testing.assert_allclose(model.actuator_gainprm[:, 0], [base.robot.control.stiffness[j] for j in names])
    np.testing.assert_allclose(model.actuator_biasprm[:, 2], [-base.robot.control.damping[j] for j in names])
    np.testing.assert_allclose(model.actuator_forcerange[:, 1], [motors[j]["effort_limit"] for j in names])
    dofs = model.jnt_dofadr[model.actuator_trnid[:, 0]]
    np.testing.assert_allclose(model.dof_armature[dofs], [motors[j]["armature"] for j in names])
    assert len(dofs) == 27
    np.testing.assert_allclose(model.dof_frictionloss[dofs], 0.01)
    assert task.robot.control.normalize_action_to == task.robot.control.action_clip_value == 8.0
    assert not task.robot.control.action_rescale
    assert scene.actions["actions"].use_default_offset
    assert scene.actions["actions"].scale == dict.fromkeys(names, 0.4)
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
    collision_count = 29  # 15 non-foot collision geoms and 14 sole capsules.
    assert collision.sum() == collision_count
    assert np.all(model.geom_condim[collision] == 4) and np.all(model.geom_priority[collision] == 1)
    np.testing.assert_allclose(model.geom_friction[collision], np.tile([1., .005, .0001], (collision_count, 1)))
    np.testing.assert_allclose(model.geom_solref[collision], np.tile([.02, 1.], (collision_count, 1)))
