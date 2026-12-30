"""Source-restricted expert rollouts must not change FB batch sampling."""

import pytest
import torch
from test_velocity_amp_sampling import _trainer

from ufo.agents.common.buffers.trajectory import get_idxs


@pytest.mark.parametrize("lazy", [False, True])
def test_command_rollout_source_is_local_to_each_draw(tmp_path, lazy):
    trainer = _trainer(tmp_path, "rp1_velocity_amp", lazy)
    expert = trainer._prepare_replay_buffers()["expert"]
    amp = trainer.train_env._env._motion_lib._motion_source_ids == 1
    draws = []

    def capture(**kwargs):
        indices = get_idxs(**kwargs)
        starts = indices.view(-1, kwargs["seq_length"])[:, 0]
        motion = torch.searchsorted(expert.start_idx[:, 0] + expert.lengths, starts.contiguous(), right=True)
        draws.append((kwargs["priorities"], motion))
        return indices

    expert._get_idxs = capture

    def check(mask, expected):
        original = expert.priorities.clone()
        batch = expert.sample(2 * 250, seq_length=250, motion_mask=mask)
        assert batch["next"]["observation"]["state"].shape[0] == 500
        weights, indices = draws[-1]
        torch.testing.assert_close(weights, torch.tensor(expected))
        assert (weights[indices] > 0).all()
        torch.testing.assert_close(expert.priorities, original)

    check(amp, [0.0, 0.0, 0.0, 0.5, 0.5])
    check(~amp, [1 / 3, 1 / 3, 1 / 3, 0.0, 0.0])
    check(None, [0.3, 0.3, 0.3, 0.05, 0.05])
    # Same length cache, new relative EMD weights in both sources.
    expert.priorities.copy_(torch.tensor([0.45, 0.36, 0.09, 0.02, 0.08]))
    check(amp, [0.0, 0.0, 0.0, 0.2, 0.8])
    check(~amp, [0.5, 0.4, 0.1, 0.0, 0.0])
    check(None, [0.45, 0.36, 0.09, 0.02, 0.08])

    # At this length the first AMP clip is ineligible, even with a positive weight.
    expert.sample(300, seq_length=300, motion_mask=amp)
    assert draws[-1][0].tolist() == [0.0, 0.0, 0.0, 1.0]
    with pytest.raises(ValueError, match="no eligible"):
        expert.sample(450, seq_length=450, motion_mask=amp)
    for invalid in (amp[:-1], amp.long(), amp[:, None]):
        with pytest.raises(ValueError, match="one boolean"):
            expert.sample(250, seq_length=250, motion_mask=invalid)
