import numpy as np

from ufo.envs.config import MJLabEnvConfig, make_mjlab_ufo_env_cfg, resolve_task_config
from ufo.tools.robot_config import builtin_robot_config, load_robot_training_spec


def test_casbot02_compiled_position_servos_match_motion_joint_order():
    training = load_robot_training_spec(builtin_robot_config("casbot02"))
    robot = training.robot
    names = robot.control_joint_names
    assert (robot.nq, robot.nv, robot.nu) == (34, 33, 27)
    assert [robot.joint_qpos_addr[name] for name in names] == list(range(7, 34))

    env = MJLabEnvConfig(
        device="cpu",
        motion_data_path="unused.pkl",
        robot_training=training.to_env_dict(),
        task_overrides=training.task_overrides,
    )
    task = resolve_task_config(env, 1)
    native = make_mjlab_ufo_env_cfg(
        task, num_envs=1, seed=0, mjcf_path=robot.xml_path, auto_reset=False, robot_training=env.robot_training,
    )
    model = native.scene.entities["robot"].build().compile()
    assert [model.joint(int(i)).name for i in model.actuator_trnid[:, 0]] == names
    kp = np.array([training.stiffness[name] for name in names])
    kd = np.array([training.damping[name] for name in names])
    effort = np.array(training.effort_limits)
    np.testing.assert_allclose(model.actuator_gainprm[:, 0], kp)
    np.testing.assert_allclose(model.actuator_biasprm[:, 1], -kp)
    np.testing.assert_allclose(model.actuator_biasprm[:, 2], -kd)
    np.testing.assert_allclose(model.actuator_forcerange, np.column_stack((-effort, effort)))
    dof_indices = model.jnt_dofadr[model.actuator_trnid[:, 0]]
    motors = env.robot_training["actuator"]["joints"]
    np.testing.assert_allclose(model.dof_armature[dof_indices], [motors[name]["armature"] for name in names])
    scale = native.actions["actions"].scale
    np.testing.assert_allclose([scale[name] for name in names], 0.25 * effort / kp)
