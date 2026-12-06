"""Release-G1 contact penalties operate on each control step's physics samples."""

import torch

from ufo.envs.rewards import pbfm_body_impact, pbfm_feet_stumble, pbfm_foot_slippage


def test_impact_uses_peak_vector_preimpact_direction_and_lane_weight():
    history = torch.zeros(5, 2, 4, 3)
    history[:, 0, 0, 0] = 10.0  # Last sample points sideways, earlier peak points down.
    history[:, 0, 2, 2] = -30.0
    history[0, 1, 1, 0] = 55.0
    history[3, 0, 2, 2] = -500.0
    velocity = torch.zeros(5, 2, 3)
    velocity[0, 0, 2] = -1.0
    velocity[1, 0, 2] = 1.0
    velocity[4, 0, 2] = -8.0

    cost = pbfm_body_impact(history, velocity, torch.tensor([100.0, 100.0, 600.0, 100.0, 100.0]))
    # 30 N on 100 N yields a static smooth-L1 cost of .125. Incoming speed
    # magnifies this; outward speed leaves only the loaded-contact penalty.
    torch.testing.assert_close(cost, torch.tensor([0.625, 0.125, 0.0, 4.0, 0.625]))


def test_slip_projects_off_the_force_direction_and_gates_each_foot_by_weight():
    forces = torch.tensor([[18.0, 0.0, 24.0], [0.0, 0.0, 0.0]]).repeat(2, 1, 1)
    velocities = torch.tensor([[0.0, 0.0, 5.0], [10.0, 10.0, 10.0]]).repeat(2, 1, 1)
    cost = pbfm_foot_slippage(forces, velocities, torch.tensor([100.0, 600.0]))
    torch.testing.assert_close(cost, torch.tensor([3.0, 0.0]))


def test_stumble_uses_individual_contacts_across_physics_substeps():
    history = torch.zeros(3, 4, 4, 3)
    # Opposing contacts on a single sole would cancel in a body net force.
    history[0, 0, 2] = torch.tensor([90.0, 0.0, -20.0])
    history[0, 1, 2] = torch.tensor([-90.0, 0.0, -20.0])
    history[1, 0, 0] = torch.tensor([30.0, 40.0, 30.0])  # Exactly at the 20 N deadband.
    history[2, 3, 1] = torch.tensor([500.0, 0.0, 0.0])
    torch.testing.assert_close(pbfm_feet_stumble(history), torch.tensor([0.5, 0.0, 1.0]))
