"""Named Casbot02 training comparisons on the same robot and motion library."""

from dataclasses import replace

from omegaconf import OmegaConf

from ufo.tools.robot_config import RobotTrainingSpec, builtin_robot_config, casbot02_rp1_actuator, casbot02_rpo_actuator

CASBOT02_PROFILES = {
    "g1": "g1_lie30",
    "rp1": "rp1_lie0_384m_seed52",
    "rp1_ff": "rp1_ff05_z10_384m_seed52",
    "rp1_half_penalty": "rp1_half_penalty_z10_384m_seed52",
    "rp1_half_action_rate": "rp1_half_action_rate_z10_384m_seed52",
    "rp1_half_action_rate_half_mass": "rp1_half_action_rate_half_mass_z10_384m_seed52",
    "rp1_velocity": "rp1_velocity_kinora_384m_seed52",
    "rp1_velocity_amp": "rp1_velocity_amp_384m_seed52",
    "rp1_velocity_amp_command": "rp1_velocity_amp_command_384m_seed52",
    "g1_release": "g1_release_lie30",
    "rpo": "rpo_lie0",
}

_HALVED_PENALTIES = {
    "rp1_half_penalty": ("penalty_action_rate", "action_jerk_l2", "joint_acc_l2"),
    "rp1_half_action_rate": ("penalty_action_rate",),
    "rp1_half_action_rate_half_mass": ("penalty_action_rate",),
}

CASBOT02_Z10_PROFILES = ("rp1_ff", *_HALVED_PENALTIES)
CASBOT02_VELOCITY_AMP_PROFILES = ("rp1_velocity_amp", "rp1_velocity_amp_command")
CASBOT02_VELOCITY_PROFILES = ("rp1_velocity", *CASBOT02_VELOCITY_AMP_PROFILES)


def apply_casbot02_profile(robot: RobotTrainingSpec, profile: str) -> RobotTrainingSpec:
    if robot.robot.name != "casbot02" or profile not in CASBOT02_PROFILES:
        raise ValueError(f"Unsupported training profile {profile!r} for robot {robot.robot.name!r}")
    if profile == "rp1_velocity_amp_command":
        baseline = apply_casbot02_profile(robot, "rp1_velocity_amp")
        fb = baseline.fb_agent_overrides
        # Keep the 50% expert allocation. Commands replace 5% of all environments from random-z exploration.
        train = {**fb.get("train", {}), "command_rollout": {"percentage": 0.05, "resample_steps": 100}}
        return replace(baseline, fb_agent_overrides={**fb, "train": train})
    if profile in CASBOT02_VELOCITY_PROFILES:
        baseline = apply_casbot02_profile(robot, "rp1")
        fb = baseline.fb_agent_overrides
        return replace(baseline, fb_agent_overrides={
            **fb, "model": {**fb.get("model", {}), "velocity_context": True},
        })
    if profile == "g1":
        return replace(
            robot,
            task_overrides={
                **robot.task_overrides,
                "lie_down_init": True,
                "lie_down_init_prob": 0.3,
                "domain_rand": {
                    **robot.task_overrides.get("domain_rand", {}),
                    "friction_range": [0.3, 1.6],
                    "foot_friction": None,
                },
            },
            actuator={**robot.actuator, "min_delay": 0, "max_delay": 2},
        )
    if profile == "g1_release":
        path = builtin_robot_config("casbot02").parents[1] / "profiles" / "casbot02_g1_release.yaml"
        release = OmegaConf.load(path)
        task = OmegaConf.merge(robot.task_overrides, release.task_overrides)
        fb = OmegaConf.merge(robot.fb_agent_overrides, release.fb_agent_overrides)
        rp1_actuator = OmegaConf.load(builtin_robot_config("rp1")).training.actuator
        return replace(
            robot,
            task_overrides=OmegaConf.to_container(task, resolve=True),
            fb_agent_overrides=OmegaConf.to_container(fb, resolve=True),
            actuator={
                **robot.actuator,
                "min_delay": rp1_actuator.min_delay,
                "max_delay": rp1_actuator.max_delay,
            },
        )

    if profile == "rpo":
        rpo = OmegaConf.to_container(OmegaConf.load(builtin_robot_config("rpo")).training, resolve=True)
        # RPO randomizes its torso; Casbot02's corresponding link is above the waist.
        task = {**rpo["task_overrides"], "lie_down_init": False, "lie_down_init_prob": 0.0}
        task["domain_rand"]["base_com_body"] = robot.torso_name
        control = rpo["control"]
        return replace(
            robot,
            task_overrides=task,
            fb_agent_overrides=rpo["fb_agent_overrides"],
            train_overrides=rpo["train_overrides"],
            action_scale=control["action_scale"],
            action_rescale=control["action_rescale"],
            action_clip_value=control["action_clip_value"],
            normalize_action_to=control["normalize_action_to"],
            actuator=casbot02_rpo_actuator(robot, rpo["actuator"]),
            # Contact material from rpo_23dof.xml; keep the Casbot02 collision shapes.
            collision_material={"condim": 4, "contype": 1, "conaffinity": 1,
                                "friction": [1.0, 0.005, 0.0001], "solref": [0.02, 1.0]},
        )

    rp1 = OmegaConf.to_container(OmegaConf.load(builtin_robot_config("rp1")).training, resolve=True)
    rp1_task = rp1["task_overrides"]
    control = rp1["control"]
    actuator = casbot02_rp1_actuator(robot, rp1["actuator"])
    if profile in _HALVED_PENALTIES:
        # The task and the FB auxiliary critic read separate copies of these weights.
        scales = rp1_task["rewards"]["reward_scales"]
        for name in _HALVED_PENALTIES[profile]:
            scales[name] *= 0.5
            rp1["fb_agent_overrides"]["aux_rewards_scaling"][name] = scales[name]
    if profile == "rp1_half_action_rate":
        rp1_task["rewards"]["reward_limit"]["soft_dof_pos_limit"] = 0.95
    elif profile == "rp1_half_action_rate_half_mass":
        # lcx_casbot02_kinora_updatez10_half_action_384 predates the soft95 run.
        rp1_task["rewards"]["reward_limit"]["soft_dof_pos_limit"] = 0.90
        rp1_task["domain_rand"].update(
            link_mass_range=[0.9, 1.1],  # Multipliers around nominal limb mass.
            base_mass_range=[-1.0, 1.0],  # Extra kg on waist_yaw_link.
        )
    if profile == "rp1_ff":
        # Both ankle axes on each leg and the waist keep zero target velocity.
        gains = {f"leg_{side}{i}_joint": 0.5 if i <= 4 else 0.0 for side in ("l", "r") for i in range(1, 7)}
        gains["waist_yaw_joint"] = 0.0
        gains.update({f"upper_{side}_{i}_joint": 0.5 for side in ("left", "right") for i in range(1, 8)})
        if set(gains) != set(robot.robot.control_joint_names):
            raise ValueError("rp1_ff requires the Casbot02 27-DoF joint layout")
        actuator["velocity_feedforward"] = gains
    task = {
        **robot.task_overrides,
        "rewards": rp1_task["rewards"],
        "domain_rand": {**robot.task_overrides.get("domain_rand", {}), **rp1_task["domain_rand"]},
        "lie_down_init": False,
        "lie_down_init_prob": 0.0,
    }
    return replace(
        robot,
        task_overrides=task,
        fb_agent_overrides=rp1["fb_agent_overrides"],
        train_overrides=rp1["train_overrides"],
        action_scale=control["action_scale"],
        action_rescale=control["action_rescale"],
        action_clip_value=control["action_clip_value"],
        normalize_action_to=control["normalize_action_to"],
        actuator=actuator,
        velocity_limits=[actuator["joints"][name]["velocity_limit"] for name in robot.robot.control_joint_names],
        # Contact time constant and damping ratio from rp1_24dof.xml.
        collision_material={"solref": [0.01, 1.0]},
    )
