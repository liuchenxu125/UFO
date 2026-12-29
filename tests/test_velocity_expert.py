"""Check world-frame metadata and next-frame pairing for both expert loaders."""

from types import SimpleNamespace

import pytest
import torch

from ufo.agents.common.buffers.trajectory import get_idxs
from ufo.motion.reference import load_expert_trajectories_from_motion_lib


def _motion_state(ids, times):
    frame = (times / 0.02).round()
    # Encode the clip id in the joint angle, then rotate the root by 90° per frame.
    angle = (frame + ids) * (torch.pi / 4)
    rotation = torch.zeros(len(times), 2, 4)
    rotation[:, 0, 2] = angle.sin()
    rotation[:, 0, 3] = angle.cos()
    rotation[:, 1, 3] = 1
    velocity = torch.zeros(len(times), 2, 3)
    velocity[:, 0] = torch.stack((ids.float(), frame, -frame), dim=-1)
    return {
        "rg_pos_t": torch.zeros_like(velocity), "rg_rot_t": rotation,
        "body_vel_t": velocity, "body_ang_vel_t": torch.zeros_like(velocity),
        "dof_pos": (10 * ids + frame)[:, None], "dof_vel": frame[:, None],
    }


@pytest.mark.parametrize("lazy", [False, True])
def test_expert_velocity_context_is_separate_from_observations(lazy):
    library = SimpleNamespace(
        _motion_lengths=torch.tensor([0.08, 0.08]), _num_unique_motions=2,
        _motion_data_keys=["a", "b"], _curr_motion_ids=torch.arange(2), all_motions_loaded=True,
        load_motions_for_training=lambda: None, get_motion_state=_motion_state,
    )
    env = SimpleNamespace(
        _motion_lib=library, device="cpu", dt=0.02, default_dof_pos=torch.zeros(1, 1),
        gravity_vec=torch.tensor([[0., 0., -1.]]),
        config=SimpleNamespace(obs=SimpleNamespace(obs_scales={}, root_height_obs=False)),
    )

    def sample(**config):
        agent = SimpleNamespace(model=SimpleNamespace(seq_length=3, **config))
        expert = load_expert_trajectories_from_motion_lib(env, agent, lazy=lazy)
        expert._get_idxs = get_idxs
        torch.manual_seed(52)
        return expert.sample(48)

    original = sample()
    assert set(original) == {"observation", "next"} and set(original["next"]) == {"observation"}
    data = sample(velocity_context=True)
    for offset, current, expected in [(0, data, original), (1, data["next"], original["next"])]:
        torch.testing.assert_close(current["observation"], expected["observation"])
        frame = torch.arange(offset, offset + 3).repeat(16).float()
        clip = original["observation"]["state"][:, 0] // 10
        assert set(clip.tolist()) == {0., 1.}
        yaw = (frame + clip) * (torch.pi / 2)
        torch.testing.assert_close(current["heading_forward_xy"], torch.stack((yaw.cos(), yaw.sin()), -1))
        torch.testing.assert_close(current["reference_velocity_world"], torch.stack((clip, frame, -frame), -1))
        torch.testing.assert_close(current["reference_velocity_valid"], torch.ones(48, 1, dtype=torch.bool))
