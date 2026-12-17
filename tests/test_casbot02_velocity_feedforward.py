import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import yaml

from ufo.agents.fb_cpr_aux.config import FBcprAuxModelConfig
from ufo.envs.actuators import velocity_feedforward_values
from ufo.envs.config import make_mjlab_ufo_env_cfg, resolve_task_config
from ufo.envs.control_randomization import VelocityFeedforwardActionCfg
from ufo.tools import export_onnx
from ufo.tools.robot_config import builtin_robot_config, load_robot_training_spec
from ufo.train import build_mjlab_config, parse_args
from ufo.training.profiles import apply_casbot02_profile


EXCLUDED = {"leg_l5_joint", "leg_l6_joint", "leg_r5_joint", "leg_r6_joint", "waist_yaw_joint"}


def _config(profile, **kwargs):
    return build_mjlab_config(
        robot_config=builtin_robot_config("casbot02"), training_profile=profile, device="cpu",
        num_envs=2, num_env_steps=384000000, seed=52, use_wandb=False,
        work_dir="/tmp/casbot02-ff-test", wandb_run_name=None, **kwargs,
    )


def test_rp1_ff_matches_kinora_z10_except_for_motor_feedforward(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train", "--robot", "casbot02", "--training-profile", "rp1_ff"])
    args = parse_args()
    assert args.work_dir == "runs/casbot02_fb_rp1_ff05_z10_384m_seed52"
    assert (args.seed, args.num_env_steps, args.update_z_every_step) == (52, 384000000, 10)
    baseline = _config("rp1", update_z_every_step=10)
    ff = _config("rp1_ff")
    assert baseline.agent == ff.agent
    saved = json.loads(ff.env.model_dump_json())
    gains = saved["robot_training"]["actuator"].pop("velocity_feedforward")
    assert saved == json.loads(baseline.env.model_dump_json())
    assert len(gains) == 27
    assert {joint for joint, value in gains.items() if value == 0} == EXCLUDED
    assert list(gains.values()).count(0.5) == 22
    assert velocity_feedforward_values(baseline.env.robot_training["actuator"], list(gains)) is None


def test_policy_step_velocity_targets_follow_mjlab_joint_order_and_partial_reset():
    env = _config("rp1_ff").env
    task = resolve_task_config(env, 2)
    cfg = make_mjlab_ufo_env_cfg(task, num_envs=2, seed=52, mjcf_path=env.mjcf_path,
                                auto_reset=False, robot_training=env.robot_training)
    action_cfg = cfg.actions["actions"]
    assert isinstance(action_cfg, VelocityFeedforwardActionCfg)
    names = list(reversed(task.robot.dof_names))
    robot = Mock()
    robot.find_joints_by_actuator_names.return_value = (list(range(27)), names)
    robot.data.default_joint_pos = torch.full((2, 27), 0.25)
    robot.data.encoder_bias = torch.zeros(2, 27)
    action = action_cfg.build(SimpleNamespace(scene={"robot": robot}, device="cpu", num_envs=2, step_dt=0.02))
    mask = torch.tensor([name not in EXCLUDED for name in names])
    commands = torch.tensor([[0.1], [-0.1]]).expand(-1, 27)

    def step(value, expected):
        action.process_actions(value)
        for _ in range(4):
            action.apply_actions()
            torch.testing.assert_close(robot.set_joint_position_target.call_args.args[0], 0.25 + 0.4 * value)
            torch.testing.assert_close(robot.set_joint_velocity_target.call_args.args[0], expected)

    zeros = torch.zeros_like(commands)
    step(commands, zeros)
    step(2 * commands, mask * commands.sign())
    step(2 * commands, zeros)
    action.reset(torch.tensor([0]))
    step(commands, mask * torch.tensor([[0.], [1.]]))
    action.reset()
    step(-commands, zeros)


@pytest.mark.parametrize("bad", [None, True, float("nan"), -0.1, 1.1, "0.5"])
def test_invalid_feedforward_map_is_rejected(bad):
    with pytest.raises(ValueError, match="velocity_feedforward"):
        velocity_feedforward_values({"model": "roboparty", "velocity_feedforward": {"hip": bad}}, ["hip"])


def test_both_networks_export_the_saved_control_settings(tmp_path, monkeypatch):
    robot = load_robot_training_spec(builtin_robot_config("casbot02"))
    ff = apply_casbot02_profile(robot, "rp1_ff")
    env = _config("rp1_ff").env
    model = SimpleNamespace(cfg=FBcprAuxModelConfig())
    with pytest.raises(ValueError, match="env_config"):
        export_onnx.export_policy_model(model, tmp_path, ff)
    def write_actor(model, folder, name, **kwargs):
        (folder / name).write_bytes(b"actor")
        return {"output_action_dim": 27}

    monkeypatch.setattr(export_onnx, "export_meta_policy_as_onnx", write_actor)
    monkeypatch.setattr(export_onnx, "export_backward_encoder_from_model", lambda model, path: path.write_bytes(b"test"))
    # Runtime reloads robot assets from the base YAML, control parameters from the run.
    export_onnx.export_tracking_onnx(model, tmp_path, robot, env_config=env)
    deployment = yaml.safe_load((tmp_path / "SimpleNamespace.deploy.yaml").read_text())
    assert deployment["joint_velocity_feedforward"] == ff.actuator["velocity_feedforward"]
    assert deployment["velocity_feedforward_dt"] == 0.02
    for name in ("SimpleNamespace", "backward_encoder"):
        assert json.loads((tmp_path / f"{name}.meta.json").read_text())["deployment"] == deployment
    actor = json.loads((tmp_path / "SimpleNamespace.meta.json").read_text())
    encoder = json.loads((tmp_path / "backward_encoder.meta.json").read_text())
    assert encoder["actor_sha256"] == actor["onnx_sha256"]
    old = export_onnx._deployment_contract(model, _config("rp1").env)["deployment"]
    assert set(deployment) - set(old) == {"joint_velocity_feedforward", "velocity_feedforward_dt"}
    assert all(deployment[key] == value for key, value in old.items())
