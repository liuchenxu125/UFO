"""Kinora baseline isolation, target alignment and segment/reset boundaries."""

import math
import sys
from types import SimpleNamespace

import pytest
import torch

from ufo.motion.velocity import heading_observation
from ufo.train import build_mjlab_config, parse_args
from ufo.training.velocity import VelocityRollout, _tracking_latents


def test_velocity_profile_uses_original_kinora(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train", "--robot", "casbot02", "--training-profile", "rp1_velocity"])
    cli = parse_args()
    assert cli.work_dir == "runs/casbot02_fb_rp1_velocity_kinora_384m_seed52"
    assert cli.data_path == "ufo/data/lafan_casbot02_50hz_10s.pkl"
    assert (cli.num_envs, cli.seed, cli.num_env_steps, cli.buffer_size) == (1024, 52, 384_000_000, 2_560_000)
    assert cli.update_z_every_step == 100
    assert cli.checkpoint_every_steps == 16_384_000
    kwargs = dict(device="cpu", num_envs=cli.num_envs, seed=cli.seed, num_env_steps=cli.num_env_steps,
                  use_wandb=False, work_dir=cli.work_dir, wandb_run_name="test", distributed_world_size=8)
    original = build_mjlab_config(**kwargs, training_profile="rp1", data_path=cli.data_path, buffer_size=cli.buffer_size)
    new = build_mjlab_config(**kwargs, training_profile="rp1_velocity")
    assert new.agent.model.velocity_context
    assert new.agent.train == original.agent.train
    assert new.agent.train.update_z_every_step == 100
    assert new.agent.aux_rewards_scaling["penalty_action_rate"] == -0.2
    task = new.env.task_overrides
    assert task["domain_rand"]["link_mass_range"] == [0.8, 1.2]
    assert task["domain_rand"]["base_mass_range"] == [-2.0, 2.0]
    assert task["rewards"]["reward_limit"]["soft_dof_pos_limit"] == 0.9
    assert "velocity_feedforward" not in new.env.robot_training["actuator"]
    assert new.agent.model.archi.b == original.agent.model.archi.b
    assert new.agent.model.archi.discriminator == original.agent.model.archi.discriminator
    assert "velocity_context" not in original.model_dump()["agent"]["model"]
    # Apart from the model inputs and the new control objectives, the entire
    # run, including the task, motor model, noise and schedule, is identical.
    old_cfg, new_cfg = original.model_dump(), new.model_dump()
    for cfg in (old_cfg, new_cfg):
        cfg["tags"].pop("training_profile")
        cfg["agent"].pop("model")
        cfg["agent"].pop("train")
    assert new_cfg == old_cfg
    assert build_mjlab_config(**kwargs, training_profile="rp1").agent == original.agent
    with pytest.raises(ValueError, match="requires --agent fb"):
        build_mjlab_config(**kwargs, training_profile="rp1_velocity", agent="tech")


class _Model:
    cfg = SimpleNamespace(seq_length=2)

    @staticmethod
    def sample_z(n, device):
        return torch.full((n, 1), -1., device=device)

    @staticmethod
    def backward_map(obs):
        return obs["state"]

    @staticmethod
    def project_z(z):
        return z


class _Expert:
    def __init__(self):
        self.calls = []

    def sample(self, size, seq_length):
        n = size // seq_length
        self.calls.append(n)
        return {
            "heading_forward_xy": torch.tensor([[1., 0.], [0., 1.], [-1., 0.]]).repeat(n, 1),
            "reference_velocity_world": torch.tensor([[1., 0., 0.], [0., 2., .1], [0., 0., 0.]]).repeat(n, 1),
            "reference_velocity_valid": torch.ones(size, 1, dtype=torch.bool),
            "next": {"observation": {"state": torch.tensor([[1.], [3.], [7.]]).repeat(n, 1)}},
        }


def _state(yaw):
    qpos = torch.zeros(4, 7)
    qpos[:, 3], qpos[:, 6] = math.cos(yaw / 2), math.sin(yaw / 2)
    return {"qpos": qpos, "qvel": torch.tensor([[0., 1., 0.]]).repeat(4, 1)}


def _transition(yaw=math.pi/2):
    state = _state(yaw)
    return {"done": torch.zeros(1, 4, 1, dtype=torch.bool),
            "next": {"observation": {}, "qpos": state["qpos"][None], "qvel": state["qvel"][None]}}


def test_velocity_commands_follow_segment_and_reset_independently():
    cfg = SimpleNamespace(rollout_expert_trajectories_length=3, rollout_expert_trajectories_percentage=.5,
                          rollout_expert_trajectories=True, velocity_error_scale_mps=.5,
                          update_z_every_step=100, use_mix_rollout=False)
    agent = SimpleNamespace(device="cpu", cfg=SimpleNamespace(train=cfg), _model=_Model())
    expert = _Expert()
    rollout = VelocityRollout(agent, 4)
    a, b = rollout.ids
    unlabelled = ~rollout.expert.flatten()
    obs = {}
    count = torch.zeros(4, 1, dtype=torch.long)
    z = rollout.before_step(obs, _state(math.pi/2), count, expert)
    assert z[a].item() == z[b].item() == 2.
    assert (z[unlabelled] == -1).all()
    assert (obs["velocity_command"][unlabelled] == 0).all()
    torch.testing.assert_close(obs["velocity_command"][a], torch.tensor([1., 0., 0., 1.]))
    torch.testing.assert_close(obs["velocity_target_yaw"][a], torch.tensor([1., 0., 0.]))
    transition = _transition()
    transition["done"][0, b] = True
    # One m/s lateral velocity error at scale .5 gives a Huber cost of 1.5.
    transition["next"]["qvel"][0, a, 0] = 1.
    expected_next_z = rollout.after_step(transition)
    aux = transition["aux_rewards"]
    assert aux["heading_context_continues"].sum() == 1
    assert aux["heading_context_continues"][0, a]
    assert aux["heading_reward"][0, a].item() == pytest.approx(-1.)
    assert aux["velocity_reward"][0, a].item() == pytest.approx(-1.5)
    assert not aux["velocity_valid"][0, b]
    assert not aux["velocity_valid"][0, unlabelled].any()
    assert (transition["next"]["observation"]["velocity_command"][0, b] == 0).all()

    count += 1
    count[b] = 0
    state = _state(math.pi/2)
    state["qvel"][a, 0] = 1.
    z = rollout.before_step(obs, state, count, expert)
    assert expert.calls == [2, 1]
    assert z[a].item() == expected_next_z[a].item() == 5.
    assert z[b].item() == 2.
    torch.testing.assert_close(obs["velocity_command"][a], torch.tensor([0., 2., .1, 1.]))
    torch.testing.assert_close(obs["heading"][a], torch.tensor([1., 1.]))
    torch.testing.assert_close(obs["heading"][b], torch.zeros(2))
    for key in obs:
        torch.testing.assert_close(transition["next"]["observation"][key][0, a], obs[key][a])

    rollout.after_step(_transition())
    count += 1
    z = rollout.before_step(obs, _state(math.pi/2), count, expert)
    assert z[a].item() == 7.
    # An explicit standstill is distinct from a random latent without a command.
    torch.testing.assert_close(obs["velocity_command"][a], torch.tensor([0., 0., 0., 1.]))
    last = _transition()
    rollout.after_step(last)
    assert not last["aux_rewards"]["heading_context_continues"][0, a]
    assert last["aux_rewards"]["heading_context_continues"][0, b]
    rollout.before_step(obs, _state(0), count + 1, expert)
    assert expert.calls == [2, 1, 1]
    torch.testing.assert_close(obs["heading"][a], torch.zeros(2))


def test_invalid_heading_has_no_command():
    targets = torch.tensor([[0., 0.], [torch.inf, 1.], [1., torch.nan], [0., 1.]])
    current = torch.tensor([[1., 0.]]).expand_as(targets)
    valid = torch.tensor([True, True, True, False])
    torch.testing.assert_close(heading_observation(current, targets, valid), torch.zeros_like(targets))


def test_latent_window_matches_ufo_with_short_tail():
    model = _Model()
    model.cfg = SimpleNamespace(seq_length=8)
    values = torch.randn(3, 250, 5)
    z = _tracking_latents(model, {"state": values.flatten(0, 1)}, 3, 250)
    expected = torch.stack([values[:, i:i+8].mean(1) for i in range(250)], dim=1)
    torch.testing.assert_close(z, expected)
