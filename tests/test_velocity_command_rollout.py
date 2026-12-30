"""Check fixed rollout lanes and joystick command alignment without a simulator."""

import math
from types import SimpleNamespace

import pytest
import torch

from ufo.agents.fb_cpr_aux.config import CommandRolloutConfig
from ufo.training.command_gaits import GAIT_LENGTHS, GAIT_SPEEDS
from ufo.training.velocity import VelocityRollout
from ufo.training.velocity_command import CommandSegments, gait_weights, sample_sticks


class Model:
    cfg = SimpleNamespace(seq_length=8, archi=SimpleNamespace(z_dim=2))

    def __init__(self):
        self.draws = []
        self.encodes = 0

    def sample_z(self, n, device):
        self.draws.append(n)
        return torch.full((n, 2), -1., device=device)

    def backward_map(self, obs):
        if len(obs["state"]) == 511:
            self.encodes += 1
        return obs["state"]

    @staticmethod
    def project_z(z):
        return z


class Expert:
    def sample(self, size, seq_length, motion_mask):
        assert motion_mask.sum() == 1
        source = int(motion_mask[1])
        return dict(heading_forward_xy=torch.tensor([[1., 0.]]).repeat(size, 1),
                    reference_velocity_world=torch.zeros(size, 3),
                    reference_velocity_valid=torch.ones(size, 1, dtype=torch.bool),
                    next={"observation": {"state": torch.full((size, 2), float(10 + source))}})


def make_rollout(monkeypatch, n, interval=100):
    cfg = SimpleNamespace(rollout_expert_trajectories=True, rollout_expert_trajectories_percentage=.5,
                          rollout_expert_trajectories_length=250, update_z_every_step=100, use_mix_rollout=False,
                          velocity_error_scale_mps=.5, command_rollout=CommandRolloutConfig(
                              percentage=.05, resample_steps=interval))
    agent = SimpleNamespace(_model=Model(), cfg=SimpleNamespace(train=cfg), device="cpu")
    rollout = VelocityRollout(agent, n)
    values = torch.arange(511, dtype=torch.float).view(-1, 1).repeat(1, 2)
    monkeypatch.setattr("ufo.training.command_gaits.prepare_command_gaits", lambda env: {"state": values})
    rollout.prepare_commands(SimpleNamespace(dt=.02, _motion_lib=SimpleNamespace(_motion_source_ids=torch.arange(2))))
    return rollout


def info(n, yaw=0.):
    qpos = torch.zeros(n, 7)
    qpos[:, 3], qpos[:, 6] = math.cos(yaw/2), math.sin(yaw/2)
    return dict(qpos=qpos, qvel=torch.zeros(n, 3))


def transition(n, yaw=0.):
    return {"done": torch.zeros(1, n, 1, dtype=torch.bool),
            "next": {"observation": {}, **{k: v[None] for k, v in info(n, yaw).items()}}}


def test_stick_sampling_and_gait_weights():
    speeds = torch.tensor(GAIT_SPEEDS)
    sticks = torch.zeros(8, 3)
    sticks[:3, 0] = speeds[:3] / speeds[2]
    sticks[3, 0] = -1
    sticks[4:6, 1] = torch.tensor([1., -1.])
    sticks[6:, 2] = torch.tensor([1., -1.])
    torch.testing.assert_close(gait_weights(sticks, speeds), torch.eye(8))
    assert not gait_weights(torch.zeros(1, 3), speeds).any()
    torch.manual_seed(52)
    random = sample_sticks(4096, "cpu")
    weights = gait_weights(random, speeds)
    assert (weights >= 0).all() and (weights.sum(1) <= 1.000001).all()
    assert (random.abs().sum(1) == 0).any() and (random.abs().sum(1) > 1).any()
    assert ((weights > 0).sum(0) > 10).all()


def test_assignment_and_cyclic_latents(monkeypatch):
    rollout = make_rollout(monkeypatch, 1024)
    assert rollout.counts == dict(kinora=461, amp=51, random_z=461, command=51)
    assert not rollout.expert[rollout.command_ids].any()
    assert rollout.conditioned.sum() == 563
    obs = {}
    count = torch.zeros(1024, 1)
    z = rollout.before_step(obs, info(1024), count, Expert())
    assert (z[rollout.ids[:461]] == 10).all() and (z[rollout.ids[461:]] == 11).all()
    random = ~rollout.conditioned.flatten()
    assert (z[random] == -1).all() and not obs["velocity_command"][random].any()
    assert obs["velocity_command"][:, -1].sum() == 563
    segments = rollout.commands
    assert isinstance(segments, CommandSegments)
    # The last action in each stride uses its own first eight B embeddings.
    start = 1
    for length in GAIT_LENGTHS:
        assert segments.library[start + length - 1, 0].item() == start + 3.5
        start += length
    rollout.before_step({}, info(1024), count + 100, Expert())
    assert rollout.agent._model.draws == [1024, 461]


def test_rotation_reward_and_successor_during_independent_resets(monkeypatch):
    rollout = make_rollout(monkeypatch, 40, interval=3)
    a, b = rollout.command_ids
    sticks = iter([[[1., 0., 0.], [0., 0., 1.]], [[0., 0., 0.]], [[-1., 0., 0.]]])
    monkeypatch.setattr("ufo.training.velocity_command.sample_sticks", lambda n, device: torch.tensor(next(sticks)))
    counts = torch.zeros(40, 1)
    obs = {}
    rollout.before_step(obs, info(40, math.pi/2), counts, Expert())
    v = .3 * GAIT_SPEEDS[2]
    torch.testing.assert_close(obs["velocity_command"][a], torch.tensor([v, 0., 0., 1.]))
    torch.testing.assert_close(rollout.velocity[a], torch.tensor([0., v, 0.]))
    delta = .3 * GAIT_SPEEDS[6] * .02
    assert obs["heading"][b, 1].item() == pytest.approx(math.sin(delta), abs=1e-6)
    data = transition(40, math.pi/2)
    data["next"]["qvel"][0, a, 1] = v
    next_z = rollout.after_step(data)
    aux = data["aux_rewards"]
    assert aux["velocity_reward"][0, a].item() == pytest.approx(0, abs=1e-6)
    assert aux["heading_reward"][0, b].item() == pytest.approx(math.cos(delta)-1, abs=1e-7)
    assert aux["heading_context_continues"][0, [a,b]].all()
    counts += 1
    z = rollout.before_step(obs, info(40, math.pi/2), counts, Expert())
    torch.testing.assert_close(z, next_z)
    for key in ("heading", "velocity_command"):
        torch.testing.assert_close(data["next"]["observation"][key][0], obs[key])
    data = transition(40, math.pi)
    data["done"][0, b] = True
    next_z = rollout.after_step(data)
    assert not data["aux_rewards"]["heading_context_continues"][0, b]
    assert not data["next"]["observation"]["velocity_command"][0, b].any()
    counts += 1
    counts[b] = 0
    z = rollout.before_step(obs, info(40, math.pi), counts, Expert())
    torch.testing.assert_close(z[a], next_z[a])
    torch.testing.assert_close(obs["velocity_command"][b], torch.tensor([0., 0., 0., 1.]))
    torch.testing.assert_close(obs["heading"][b], torch.zeros(2), atol=1e-6, rtol=0)
    assert obs["velocity_command"][a, 0] > 0
    data = transition(40, math.pi)
    rollout.after_step(data)
    continues = data["aux_rewards"]["heading_context_continues"]
    assert not continues[0, a] and continues[0, b]
    rollout.before_step(obs, info(40, math.pi), counts+1, Expert())
    assert rollout.agent._model.encodes == 2
    metrics = rollout.commands.take_metrics()
    assert metrics["command/valid_fraction"] == pytest.approx(5/6)
    assert all(x.isfinite() for x in metrics.values())
    assert not rollout.commands.totals.any()
