"""Named Casbot02 training comparisons on the same robot and motion library."""

from dataclasses import replace

from omegaconf import OmegaConf

from ufo.tools.robot_config import RobotTrainingSpec, builtin_robot_config, casbot02_rp1_actuator, casbot02_rpo_actuator

CASBOT02_PROFILES = {"g1": "g1_lie30", "rp1": "rp1_lie0", "g1_release": "g1_release_lie30", "rpo": "rpo_lie0"}


def apply_casbot02_profile(robot: RobotTrainingSpec, profile: str) -> RobotTrainingSpec:
    if robot.robot.name != "casbot02" or profile not in CASBOT02_PROFILES:
        raise ValueError(f"Unsupported training profile {profile!r} for robot {robot.robot.name!r}")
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
    rp1_fb = rp1["fb_agent_overrides"]
    task = {
        **robot.task_overrides,
        "rewards": rp1_task["rewards"],
        "domain_rand": {**robot.task_overrides.get("domain_rand", {}), **rp1_task["domain_rand"]},
        "lie_down_init": False,
        "lie_down_init_prob": 0.0,
    }
    # Only the reward signals and their contribution to the actor objective
    # come from RP1. Keep the optimizer, precision and training schedule paired.
    fb = {
        **robot.fb_agent_overrides,
        "aux_rewards": rp1_fb["aux_rewards"],
        "aux_rewards_scaling": rp1_fb["aux_rewards_scaling"],
        "train": {
            **robot.fb_agent_overrides.get("train", {}),
            **{key: rp1_fb["train"][key] for key in ("reg_coeff", "reg_coeff_aux")},
        },
    }
    return replace(robot, task_overrides=task, fb_agent_overrides=fb, actuator=casbot02_rp1_actuator(robot, rp1["actuator"]))
