from types import SimpleNamespace

import pytest
import torch

from ufo.envs.control_randomization import PolicyActionDelay, TorqueRfiActionCfg


def test_policy_frame_delay_and_partial_episode_reset():
    template = torch.zeros(3, 2)
    fifo = PolicyActionDelay((0, 2), template)
    fifo.lags[:] = torch.tensor([0, 1, 2])
    for step, expected in enumerate(([1, 0, 0], [2, 1, 0], [3, 2, 1]), start=1):
        commands = torch.full_like(template, step)
        delayed = fifo.push(commands)
        torch.testing.assert_close(delayed, template + torch.tensor(expected)[:, None])
        torch.testing.assert_close(commands, template + step)

    fifo.reset(torch.tensor([1]))
    assert fifo.history[:, 1].count_nonzero() == 0
    assert 0 <= fifo.lags[1] <= 2
    fifo.lags[1] = 2
    delayed = fifo.push(torch.full_like(template, 4))
    torch.testing.assert_close(delayed, template + torch.tensor([4, 0, 2])[:, None])


@pytest.mark.parametrize("invalid", [(-1, 2), (2, 1), (1,), (0, 1.5)])
def test_invalid_policy_lag_range(invalid):
    with pytest.raises(ValueError, match="ctrl_delay_step_range"):
        PolicyActionDelay(invalid, torch.zeros(3, 1))


def test_rfi_resamples_at_each_apply_owns_only_controlled_joint_forces():
    # mjlab may resolve joints in a different order than the policy outputs.
    count = 8
    joints = torch.zeros(count, 3)
    targets = torch.zeros_like(joints)

    def set_target(target, joint_ids):
        targets[:, joint_ids] = target

    robot = SimpleNamespace(
        find_joints_by_actuator_names=lambda names: ([2, 0], ["ankle", "hip"]),
        indexing=SimpleNamespace(joint_v_adr=torch.tensor([6, 7, 8])),
        data=SimpleNamespace(default_joint_pos=joints, encoder_bias=joints),
        set_joint_position_target=set_target,
    )
    forces = torch.full((count, 9), 70.0)
    env = SimpleNamespace(device="cpu", num_envs=count, scene={"robot": robot},
                          sim=SimpleNamespace(data=SimpleNamespace(qfrc_applied=forces)))
    cfg = TorqueRfiActionCfg(entity_name="robot", actuator_names=("hip", "ankle"), rfi_lim=0.1,
                             effort_limits={"hip": 100.0, "ankle": 30.0})
    term = cfg.build(env)
    actions = torch.full((count, 2), 0.25)
    term.process_actions(actions)
    previous = forces.clone()
    # 4 physics substeps per policy frame, with one unchanged position target.
    for _ in range(4):
        term.apply_actions()
        assert torch.all(forces[:, 6].abs() <= 10)
        assert torch.all(forces[:, 8].abs() <= 3)
        assert not torch.equal(forces[:, 6], previous[:, 6])
        assert (forces[:, :6] == 70).all() and (forces[:, 7] == 70).all()
        torch.testing.assert_close(targets[:, [2, 0]], actions)
        previous = forces.clone()
    term.reset(torch.arange(0, count, 2))
    assert forces[::2, 6::2].count_nonzero() == 0
    torch.testing.assert_close(forces[1::2], previous[1::2])
    term.reset()
    assert forces[:, 6::2].count_nonzero() == 0
    assert (forces[:, :6] == 70).all() and (forces[:, 7] == 70).all()
