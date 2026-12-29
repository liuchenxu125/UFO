"""Casbot02 velocity inputs, privileged supervision and portable Actor export."""

import json

import gymnasium as gym
import numpy as np
import pytest
import torch

from ufo.agents.fb_cpr_aux.config import build_fb_agent
from ufo.agents.fb_cpr_aux.model import FBcprAuxModel
from ufo.envs.config import MJLabEnvConfig
from ufo.tools.export_onnx import export_tracking_onnx
from ufo.tools.robot_config import builtin_robot_config, load_robot_training_spec
from ufo.training.profiles import apply_casbot02_profile


def _model():
    # Retain real deployment dimensions with narrow hidden layers for CPU tests.
    dims = {"state": 60, "last_action": 27, "history_actor": 348, "privileged_state": 448}
    space = gym.spaces.Dict({k: gym.spaces.Box(-np.inf, np.inf, (v,)) for k, v in dims.items()})
    cfg = build_fb_agent(device="cpu", overrides={"model": {
        "velocity_context": True,
        "archi": {k: {"hidden_dim": 32} for k in ("actor", "f", "b", "critic", "discriminator")},
    }})
    model = cfg.model.build(space, 27)
    assert set(space.keys()) == set(dims)
    obs = {k: torch.randn(4, v.shape[0]) for k, v in model.obs_space.items()}
    obs["velocity_command"][:, -1] = 1
    return model, obs


def test_velocity_actor_has_no_privileged_leak_or_policy_gradient_to_estimator():
    model, obs = _model()
    actor = model._actor.requires_grad_(True)
    normalized = model._normalize(obs)
    for key in ("heading", "velocity_command", "velocity_target_yaw"):
        torch.testing.assert_close(normalized[key], obs[key])
    z = model.backward_map({k: obs[k] for k in ("state", "privileged_state")})
    policy_obs = {k: obs[k] for k in ("state", "last_action", "history_actor", "heading", "velocity_command")}
    dist = actor(model._normalize(policy_obs), z, 0.05)
    torch.testing.assert_close(dist.mean, model.act(obs, z))
    assert dist.velocity_estimate.shape == (4, 3)
    dist.mean.sum().backward()
    assert all(p.grad is None for p in actor.velocity_estimator.parameters())
    (dist.velocity_estimate - obs["velocity_target_yaw"]).square().mean().backward()
    assert all(p.grad is not None for p in actor.velocity_estimator.parameters())
    assert "velocity_context" not in build_fb_agent().model_dump()["model"]
    assert "lr_context_critic" not in build_fb_agent().model_dump()["train"]


def test_velocity_checkpoint_and_onnx_roundtrip(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    model, obs = _model()
    model._prepare_for_train()
    model.save(tmp_path / "model")
    loaded = FBcprAuxModel.load(tmp_path / "model", device="cpu", load_target_networks=False)
    assert not hasattr(loaded, "_target_context_critic")
    z = model.sample_z(4)
    torch.testing.assert_close(model.act(obs, z), loaded.act(obs, z))

    spec = apply_casbot02_profile(load_robot_training_spec(builtin_robot_config("casbot02")), "rp1_velocity")
    env = MJLabEnvConfig(
        device="cpu", motion_data_path="unused.pkl", mjcf_path=spec.robot.xml_path,
        robot_training=spec.to_env_dict(), task_overrides=spec.task_overrides,
    )
    export_tracking_onnx(loaded, tmp_path, spec, env_config=env)
    meta = json.loads((tmp_path / "FBcprAuxModel.meta.json").read_text())
    assert meta["actor_input_keys"] == ["state", "last_action", "history_actor", "heading", "velocity_command"]
    assert meta["observation_order"][-2:] == ["heading", "velocity_command"]
    assert meta["velocity_estimator_inside_actor"] and meta["actor_obs_dim"] == 697
    assert meta["velocity_command_layout"] == ["vx", "vy", "vz", "valid"]
    session = ort.InferenceSession(str(tmp_path / "FBcprAuxModel.onnx"), providers=["CPUExecutionProvider"])
    packed = torch.cat([*(obs[k] for k in meta["actor_input_keys"]), z], dim=-1)
    actual = session.run(["action"], {"actor_obs": packed.numpy()})[0]
    np.testing.assert_allclose(actual, model.act(obs, z).numpy(), rtol=1e-4, atol=1e-5)
