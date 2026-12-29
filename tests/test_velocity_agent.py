"""CPU checks for the optional RP1 velocity objectives on top of FB-CPR-Aux."""

from unittest.mock import Mock, patch

import gymnasium as gym
import pytest
import torch

from ufo.agents.fb_cpr_aux.config import build_fb_agent
from ufo.agents.fb_cpr_aux.velocity_agent import VelocityBatch, relabel_motion_commands


def _batches():
    dims = {"state": 10, "last_action": 2, "history_actor": 48, "privileged_state": 14}
    space = gym.spaces.Dict({name: gym.spaces.Box(-10.0, 10.0, shape=(n,)) for name, n in dims.items()})

    def obs():
        return {name: torch.randn(4, n) for name, n in dims.items()}

    def expert_frame(heading):
        return {
            "observation": obs(),
            "heading_forward_xy": torch.tensor([heading] * 4),
            "reference_velocity_world": torch.tensor([[float(i), 0.0, 0.5] for i in range(4)]),
            "reference_velocity_valid": torch.ones(4, 1, dtype=torch.bool),
        }

    def frame():
        return {
            "observation": {
                **obs(),
                "heading": torch.tensor([[1.0, -1.0]] * 4),
                "velocity_command": torch.tensor([[0.1, 0.2, 0.3, 1.0]] * 4),
                "velocity_target_yaw": torch.randn(4, 3),
            },
            "z": torch.randn(4, 4),
        }

    expert = {**expert_frame([1.0, 0.0]), "next": expert_frame([0.0, 1.0])}
    train = {
        **frame(),
        "action": torch.rand(4, 2),
        "next": {**frame(), "terminated": torch.zeros(4, 1, dtype=torch.bool)},
        "aux_rewards": {
            "heading_valid": torch.tensor([[True], [True], [False], [False]]),
            "velocity_valid": torch.tensor([[True], [False], [False], [False]]),
            "heading_context_continues": torch.zeros(4, 1, dtype=torch.bool),
            "heading_reward": torch.tensor([[-1.0], [-0.5], [-10.0], [-10.0]]),
            "velocity_reward": torch.tensor([[-0.25], [-10.0], [-10.0], [-10.0]]),
            "root_heading_xy": torch.tensor([[0.0, 1.0]] * 4),
            "next_root_heading_xy": torch.tensor([[0.0, 1.0]] * 4),
        },
    }
    return space, expert, train


def test_relabel_pairs_expert_commands_with_z_without_changing_rollout():
    _, expert, train = _batches()
    meta = train["aux_rewards"]
    meta["heading_context_continues"][0] = True
    batch = VelocityBatch.from_replay(train, train["observation"], train["next"]["observation"], train["z"])
    torch.testing.assert_close(batch.next_z[0], train["next"]["z"][0])
    torch.testing.assert_close(batch.next_z[1:], train["z"][1:])
    obs, following = relabel_motion_commands(
        batch,
        meta,
        expert,
        torch.tensor([[True], [True], [True], [False]]),
        torch.tensor([[1], [0], [2], [1]]),
        torch.tensor([3, 2, 1, 0]),
    )
    # The expert faces east and turns north. The robot stays facing north.
    torch.testing.assert_close(obs["heading"][0], torch.zeros(2))
    torch.testing.assert_close(following["heading"][0], torch.ones(2))
    for frame in (obs, following):
        torch.testing.assert_close(frame["velocity_command"][0], torch.tensor([3.0, 0.0, 0.5, 1.0]))
        assert not frame["heading"][1:3].any() and not frame["velocity_command"][1:3].any()
        torch.testing.assert_close(frame["velocity_command"][3], torch.tensor([0.1, 0.2, 0.3, 1.0]))
    torch.testing.assert_close(batch.obs["velocity_command"][0], torch.tensor([0.1, 0.2, 0.3, 1.0]))
    assert obs["velocity_target_yaw"] is batch.obs["velocity_target_yaw"]


def test_context_update_masks_and_checkpoint(tmp_path):
    torch.manual_seed(52)
    space, expert, train = _batches()
    cfg = build_fb_agent(
        device="cpu",
        overrides={
            "model": {
                "velocity_context": True,
                "seq_length": 2,
                "archi": {
                    "z_dim": 4,
                    **{k: {"hidden_dim": 16, "hidden_layers": 2} for k in ("actor", "f", "b", "critic", "discriminator")},
                },
            },
            "train": {"batch_size": 4, "relabel_ratio": 1.0, "use_bf16_amp": True},
            "aux_rewards": [],
        },
    )
    agent = cfg.build(space, 2)
    replay = {"expert": Mock(), "train": Mock()}
    replay["expert"].sample.return_value = expert
    replay["train"].sample.return_value = train
    metrics = agent.update(replay, step=0)
    assert all(torch.isfinite(value).all() for value in metrics.values())
    # Clip boundaries never bootstrap. Only two heading rows and one velocity row count.
    assert metrics["heading_target_Q"].item() == pytest.approx(-0.75)
    assert metrics["velocity_target_Q"].item() == pytest.approx(-0.25)
    assert metrics["heading_valid_fraction"].item() == pytest.approx(0.5)
    assert metrics["velocity_valid_fraction"].item() == pytest.approx(0.25)
    assert metrics["velocity_estimator_loss"] > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in agent._model._actor.velocity_estimator.parameters())
    assert agent.context_critic_optimizer.state
    agent.save(tmp_path)
    loaded = type(agent).load(tmp_path, device="cpu")
    torch.testing.assert_close(loaded._model.state_dict(), agent._model.state_dict())
    torch.testing.assert_close(loaded.context_critic_optimizer.state_dict(), agent.context_critic_optimizer.state_dict())

    # A missing next velocity label stops only the velocity TD target.
    train["aux_rewards"]["heading_context_continues"][0] = True
    train["next"]["observation"]["velocity_command"][0, -1] = 0
    target_heads = (torch.ones(2, 4, 1), torch.ones(2, 4, 1))
    with patch.object(loaded._model._target_context_critic, "forward", return_value=target_heads):
        metrics = loaded.update(replay, step=1)
    assert metrics["heading_target_Q"].item() == pytest.approx(-0.75 + cfg.train.discount / 2)
    assert metrics["velocity_target_Q"].item() == pytest.approx(-0.25)

    # A rank with no tracking rows must still execute the same gradient collectives.
    for name in ("heading_valid", "velocity_valid"):
        train["aux_rewards"][name].zero_()
    metrics = loaded.update(replay, step=2)
    for name in ("heading_critic_loss", "velocity_critic_loss", "Q_heading", "Q_velocity"):
        assert metrics[name] == 0
    assert metrics["velocity_estimator_loss"] > 0
