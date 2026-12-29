"""Successor latents for motion-conditioned replay without duplicating storage."""

import pytest
import torch

from ufo.agents.common.buffers.trajectory import ReplayBuffer, get_idxs


def _replay():
    buffer = ReplayBuffer(capacity=4, n_dim=2, output_key_t=["z", "aux_rewards"])
    buffer._get_idxs = get_idxs
    return buffer


def _append(buffer, step, *, velocity=True):
    # Encode both the step and environment so cross-lane reads are visible.
    z = torch.tensor([[10.0 * step, -step], [10.0 * step + 1, -step]])
    data = {
        "z": z[None],
        "done": torch.zeros(1, 2, 1, dtype=torch.bool),
        "next": {"observation": z[None] + 1},
        "aux_rewards": {"base_reward": torch.zeros(1, 2, 1)},
    }
    if velocity:
        # An expert clip can end while the physical episode continues.
        data["aux_rewards"]["heading_context_continues"] = torch.tensor([[[True], [step % 2 == 1]]])
    buffer.extend(data)
    assert buffer.latest_next_z is None
    if velocity:
        buffer.latest_next_z = z + 1000  # A distinct sentinel for the newest row.


@pytest.mark.parametrize("steps", [1, 3, 4, 6])
def test_velocity_replay_reads_same_lane_through_wrap_and_clip_boundaries(steps):
    buffer = _replay()
    for step in range(steps):
        _append(buffer, step)
    assert "z" not in buffer.storage["next"]
    for batch in (buffer.get_full_buffer(), buffer.sample(128)):
        z = batch["z"]
        step, env = z[:, 0] // 10, z[:, 0] % 10
        continues = ((env == 0) | (step % 2 == 1)).unsqueeze(-1)
        torch.testing.assert_close(batch["aux_rewards"]["heading_context_continues"], continues)
        successor = torch.where((step == steps - 1).unsqueeze(-1), z + 1000, z + torch.tensor([10, -1]))
        torch.testing.assert_close(batch["next"]["z"], torch.where(continues, successor, z))
        torch.testing.assert_close(batch["next"]["observation"], z + 1)


def test_velocity_replay_resume_does_not_bridge_simulator_reset(tmp_path):
    buffer = _replay()
    for step in range(6):
        _append(buffer, step)
    buffer.save(tmp_path)
    restored = ReplayBuffer.load(tmp_path)
    assert restored.latest_next_z is None
    before = restored.get_full_buffer()
    tail = before["z"][:, 0] >= 50
    assert not before["aux_rewards"]["heading_context_continues"][tail].any()
    torch.testing.assert_close(before["next"]["z"][tail], before["z"][tail])
    # The trainer seals the checkpoint tail before collecting a new episode.
    last = (restored._idx - 1) % restored.capacity
    restored.storage["done"][last] = True
    restored.storage["aux_rewards"]["heading_context_continues"][last] = False
    _append(restored, 100)
    after = restored.get_full_buffer()
    step = after["z"][:, 0] // 10
    assert (step == 5).sum() == 2
    torch.testing.assert_close(after["next"]["z"][step == 5], after["z"][step == 5])
    assert after["next"]["z"][after["z"][:, 0] == 1000, 0].item() == 2000


def test_plain_replay_does_not_add_next_z():
    buffer = _replay()
    _append(buffer, 0, velocity=False)
    assert set(buffer.sample(2)["next"]) == {"observation"}
    assert set(buffer.get_full_buffer()["next"]) == {"observation"}
