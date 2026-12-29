"""Check the frame pairing and yaw alignment in velocity-conditioned Tracking."""

import csv
import math
from types import SimpleNamespace

import pytest
import torch

from ufo.training import evaluation
from ufo.training.logging import CSVLogger


def _quats(degrees):
    half_angle = torch.deg2rad(torch.tensor(degrees, dtype=torch.float32)) / 2
    zero = torch.zeros_like(half_angle)
    return torch.stack((zero, zero, half_angle.sin(), half_angle.cos()), dim=-1)


def _reference(motion):
    if motion == 0:
        yaw = [0, -90, 180]
        velocity = [[-1, 0, 0.5], [0, 1, 0.25], [0, 0, 0]]
    else:
        yaw = [90, 180, -90, 0]
        velocity = [[0, 1, 0.1], [0, 2, 0.2], [-1, 0, 0.3], [0, 0, 0]]
    n = len(yaw)
    return {"state": (10 * motion + torch.arange(n).float())[:, None]}, {
        "dof_pos": torch.zeros(n, 1),
        "ref_dof_vel": torch.zeros(n, 1),
        "ref_body_pos": torch.zeros(n, 1, 3),
        "ref_body_rots": _quats(yaw)[:, None],
        "ref_body_vels": torch.tensor(velocity)[:, None],
        "ref_body_angular_vels": torch.zeros(n, 1, 3),
    }


def _info(yaw):
    qpos = torch.zeros(3, 8)
    qpos[:, 3:7] = _quats(yaw)[:, [3, 0, 1, 2]]  # VectorEnv uses wxyz, references use xyzw.
    return {"qpos": qpos, "qvel": torch.tensor([[1.0, 0.0, 0.5]]).expand(3, 3)}


def test_velocity_tracking_uses_current_command_and_next_latent(monkeypatch):
    monkeypatch.setattr(evaluation.random, "shuffle", lambda _: None)
    monkeypatch.setattr(evaluation, "get_backward_observation", lambda core, motion, **kw: _reference(motion))
    calls = []

    def actor(obs, z, std):
        assert set(obs) == {"state", "heading", "velocity_command"}
        calls.append((obs["heading"], obs["velocity_command"], z))
        return SimpleNamespace(mean=torch.zeros(3, 1), velocity_estimate=torch.zeros(3, 3))

    model = SimpleNamespace(
        cfg=SimpleNamespace(velocity_context=True, actor_std=0.05),
        tracking_inference=lambda obs: obs["state"],
        actor=actor,
    )
    core = SimpleNamespace(
        num_envs=3, num_dof=1, device="cpu", dof_pos=torch.zeros(3, 1), dt=0.02,
        mjlab_env=SimpleNamespace(cfg=SimpleNamespace(episode_length_s=10.0)),
        _motion_lib=SimpleNamespace(all_motions_loaded=True, curr_motion_keys=["short", "long"]),
    )
    # Lanes 0 and 2 track the same clip with different initial world headings.
    states = iter([[0, 180, -90], [-90, 0, 180], [0, 0, 0]])

    def step(action, *, to_numpy):
        assert not to_numpy
        dones = torch.zeros(3, dtype=torch.bool)
        return {"state": action}, None, dones, dones, _info(next(states))

    env = SimpleNamespace(
        _env=core, include_last_action=False, step=step,
        reset=lambda **kw: ({"state": core.dof_pos}, _info([0, 90, 180])),
    )
    result = evaluation._evaluate_motion_batch([1, 0], SimpleNamespace(_model=model), env, disable_tqdm=True)

    heading, velocity, z = map(torch.stack, zip(*calls))
    torch.testing.assert_close(z[..., 0], torch.tensor([[11., 1., 11.], [12., 2., 12.], [13., 1., 13.]]))
    torch.testing.assert_close(heading[0], torch.zeros(3, 2))
    torch.testing.assert_close(heading[1], torch.tensor([[1., 1.], [2., 0.], [0., 0.]]))
    torch.testing.assert_close(velocity[0], torch.tensor([[1., 0., .1, 1.], [-1., 0., .5, 1.], [1., 0., .1, 1.]]))
    torch.testing.assert_close(velocity[1], torch.tensor([[2., 0., .2, 1.], [1., 0., .25, 1.], [0., -2., .2, 1.]]))
    # Wrapped steps of the short motion must not enter the per-motion means.
    short = result["short"]
    assert short["emd"] == 0.0
    assert short["velocity_tracking_error_m_s"] == pytest.approx(1 + math.sqrt(0.5))
    assert short["heading_tracking_error_deg"] == pytest.approx(90.0)
    assert short["velocity_estimator_mae_x_m_s"] == pytest.approx(0.5)
    assert short["velocity_estimator_rmse_y_m_s"] == pytest.approx(math.sqrt(0.5))
    assert short["velocity_estimator_bias_z_m_s"] == pytest.approx(-0.5)


def test_velocity_tracking_csv_preserves_legacy_metrics(monkeypatch, tmp_path):
    monkeypatch.setattr(evaluation, "get_backward_observation", lambda core, motion, **kw: _reference(motion))
    core = SimpleNamespace(
        num_envs=3, num_dof=1, device="cpu", dof_pos=torch.zeros(3, 1), dt=0.02,
        mjlab_env=SimpleNamespace(cfg=SimpleNamespace(episode_length_s=10.0)),
        _motion_lib=SimpleNamespace(all_motions_loaded=True, _num_unique_motions=1, curr_motion_keys=["short"]),
        set_is_training=lambda: None,
    )
    obs = {"state": core.dof_pos}
    done = torch.zeros(3, dtype=torch.bool)
    info = _info([0, 0, 0])
    env = SimpleNamespace(
        _env=core, include_last_action=False, reset=lambda **kw: (obs, info),
        step=lambda action, **kw: (obs, None, done, done, info),
    )
    model = SimpleNamespace(
        cfg=SimpleNamespace(actor_std=0.05), tracking_inference=lambda obs: obs["state"],
        actor=lambda *args: SimpleNamespace(mean=core.dof_pos, velocity_estimate=torch.zeros(3, 3)),
    )
    agent = SimpleNamespace(_model=model, act=lambda obs, z, mean: core.dof_pos)
    runner = evaluation.TrackingEvaluationConfig().build()
    rows = {}
    for name in ("rp1", "rp1_velocity"):
        if name == "rp1_velocity":
            model.cfg.velocity_context = True
        logger = CSVLogger(tmp_path / f"{name}.csv")
        _, summary = runner.run(timestep=42, agent_or_model=agent, env=env, logger=logger)
        with logger.filename.open(newline="") as stream:
            rows[name], = csv.DictReader(stream)
        assert float(rows[name]["emd"]) == summary["emd"] == 0.0
    assert rows["rp1"].items() <= rows["rp1_velocity"].items()
    assert "velocity_estimator_mae_x_m_s" not in rows["rp1"]
    assert float(rows["rp1_velocity"]["velocity_estimator_mae_x_m_s"]) == 1.0
