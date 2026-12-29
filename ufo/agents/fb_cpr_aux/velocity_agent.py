"""Motion-conditioned objectives for the optional Casbot02 velocity profile.

Adapt the RP1-UFO heading/velocity objectives from zerojuhao/roboparty_train
(7831daa, rsl_rl/algorithms/pufo.py) to UFO's existing FB-CPR-Aux update.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ufo.agents.common.networks import _soft_update_params


@dataclass(frozen=True)
class VelocityBatch:
    """Keep collection-time inputs separate from the FB relabelling pass."""

    obs: dict[str, torch.Tensor]
    next_obs: dict[str, torch.Tensor]
    z: torch.Tensor
    next_z: torch.Tensor
    continues: torch.Tensor
    heading_valid: torch.Tensor
    velocity_valid: torch.Tensor
    heading_reward: torch.Tensor
    velocity_reward: torch.Tensor

    @classmethod
    def from_replay(cls, batch, obs, next_obs, z):
        def column(name):
            return batch["aux_rewards"][name].to(z.device).reshape(-1, 1)

        # A context ends at either a reset or a clip boundary. Never bootstrap
        # with the latent (or command) of the next independently chosen clip.
        continues = column("heading_context_continues").bool()
        return cls(
            obs=obs,
            next_obs=next_obs,
            z=z,
            next_z=torch.where(continues, batch["next"]["z"].to(z.device), z),
            continues=continues,
            heading_valid=column("heading_valid").bool(),
            velocity_valid=column("velocity_valid").bool(),
            heading_reward=column("heading_reward"),
            velocity_reward=column("velocity_reward"),
        )


@torch.no_grad()
def relabel_motion_commands(context, metadata, expert, mask, source, indices):
    """Relabel commands with exactly the expert permutation used for z.

    Goal and random samples have no matching trajectory. Clear both commands
    on those rows. On expert rows align both poses to the *same* yaw anchor.
    The command keys use identity normalization in the velocity profile.
    """
    from ufo.motion.velocity import align_world_vector, heading_observation, velocity_observation

    device = context.z.device
    anchor = metadata["root_heading_xy"].to(device)
    ref_anchor = expert["heading_forward_xy"].to(device)[indices]
    from_expert = source == 1

    def replace(obs, ref, current, target):
        valid = from_expert & ref["reference_velocity_valid"].to(device)[indices].reshape(-1, 1).bool()
        velocity = align_world_vector(ref["reference_velocity_world"].to(device)[indices], ref_anchor, anchor)
        return {
            **obs,
            "heading": torch.where(mask, heading_observation(current, target, from_expert), obs["heading"]),
            "velocity_command": torch.where(mask, velocity_observation(velocity, current, valid), obs["velocity_command"]),
        }

    next_heading = metadata["next_root_heading_xy"].to(device)
    ref_next = expert["next"]["heading_forward_xy"].to(device)[indices]
    target = align_world_vector(ref_next, ref_anchor, anchor)
    return replace(context.obs, expert, anchor, anchor), replace(context.next_obs, expert["next"], next_heading, target)


def _masked_mean(value, valid):
    """Average over labelled rows only, including batches without any labels."""
    return torch.where(valid, value, 0.0).sum() / valid.sum().clamp_min(1)


def update_context_critic(agent, batch: VelocityBatch, action):
    """One optimizer step for the two shared context heads, using original z."""
    model, cfg = agent._model, agent.cfg.train
    with torch.no_grad(), agent._autocast_context():
        dist = model._actor(batch.next_obs, batch.next_z, model.cfg.actor_std)
        # Use distinct samples for the two target values, as for the base critics.
        next_qs = [
            model._target_context_critic(
                batch.next_obs, batch.next_z, agent.sample_action_from_norm_obs(batch.next_obs, batch.next_z, dist)
            )[i]
            for i in range(2)
        ]
    with agent._autocast_context():
        current_qs = model._context_critic(batch.obs, batch.z, action)

    discount = cfg.discount * batch.continues
    velocity_discount = discount * (batch.next_obs["velocity_command"][:, -1:] > 0)
    heads = (
        ("heading", batch.heading_valid, batch.heading_reward, discount, cfg.heading_critic_pessimism_penalty),
        ("velocity", batch.velocity_valid, batch.velocity_reward, velocity_discount, cfg.velocity_critic_pessimism_penalty),
    )
    losses, metrics = [], {}
    for qs, target_qs, (name, valid, reward, gamma, penalty) in zip(current_qs, next_qs, heads):
        qs = qs.float()
        next_value = agent.get_targets_uncertainty(target_qs.float(), penalty)[2]
        target = reward + gamma * next_value
        # Sum the ensemble axis before averaging, matching UFO's critic loss.
        loss = 0.5 * _masked_mean((qs - target).square().sum(dim=0), valid)
        losses.append(loss)
        metrics[f"{name}_critic_loss"] = loss.detach()
        metrics[f"{name}_Q"] = _masked_mean(qs.detach().mean(dim=0), valid)
        metrics[f"{name}_target_Q"] = _masked_mean(target, valid)
        metrics[f"{name}_valid_fraction"] = valid.float().mean()
        metrics[f"{name}_reward"] = _masked_mean(reward, valid)

    # All ranks participate even if one rank sampled no valid expert rows.
    agent.context_critic_optimizer.zero_grad(set_to_none=True)
    sum(losses).backward()
    agent._sync_gradients(model._context_critic.parameters())
    agent.context_critic_optimizer.step()
    with torch.no_grad():
        _soft_update_params(
            tuple(model._context_critic.parameters()), tuple(model._target_context_critic.parameters()), cfg.critic_target_tau
        )
    return metrics


def context_actor_loss(agent, batch: VelocityBatch, estimate, weight):
    """Train command following on collected contexts and estimate current root speed on all rows."""
    cfg = agent.cfg.train
    action = agent.sample_action_from_norm_obs(batch.obs, batch.z)
    with agent._autocast_context():
        qs = agent._model._context_critic(batch.obs, batch.z, action)
    heading, velocity = (
        _masked_mean(agent.get_targets_uncertainty(q.float(), cfg.actor_pessimism_penalty)[2], valid)
        for q, valid in zip(qs, (batch.heading_valid, batch.velocity_valid))
    )
    target = batch.obs["velocity_target_yaw"].detach().float()
    estimate = estimate.float()
    estimator_loss = F.mse_loss(estimate, target)
    loss = cfg.velocity_estimator_loss_coef * estimator_loss - weight * (
        cfg.reg_coeff_heading * heading + cfg.reg_coeff_velocity * velocity
    )
    return loss, {
        "Q_heading": heading.detach(),
        "Q_velocity": velocity.detach(),
        "velocity_estimator_loss": estimator_loss.detach(),
        **{f"velocity_estimator/mae_{axis}": value for axis, value in zip("xyz", (estimate.detach() - target).abs().mean(0))},
    }
