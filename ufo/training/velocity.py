"""RP1-UFO motion-conditioned rollout for Casbot02, with no command sampler.

Each expert environment follows one aligned segment at a time. Its targets
and latent are gathered together, including when only one environment resets.
"""

import torch
import torch.nn.functional as F

from ufo.math import wxyz_to_xyzw
from ufo.motion.velocity import (
    align_world_vector,
    heading_observation,
    heading_xy,
    velocity_observation,
    world_to_yaw,
)


def _tracking_latents(model, observation, count, length):
    """UFO's forward-looking mean of B(s[t+1]), with shorter windows at the tail."""
    z = model.backward_map(observation).reshape(count, length, -1).float()
    window = min(length, model.cfg.seq_length)
    # Prefix sums avoid launching a separate reduction for every expert frame.
    prefix = F.pad(z.cumsum(dim=1), (0, 0, 1, 0))
    start = torch.arange(length, device=z.device)
    end = (start + window).clamp_max(length)
    return model.project_z((prefix[:, end] - prefix[:, :-1]) / (end - start)[:, None])


class VelocityRollout:
    """Transient per-environment reference state. A simulator reset discards it."""

    def __init__(self, agent, num_envs):
        self.agent = agent
        cfg = agent.cfg.train
        self.length = cfg.rollout_expert_trajectories_length
        n = int(num_envs * cfg.rollout_expert_trajectories_percentage) if cfg.rollout_expert_trajectories else 0
        device = agent.device
        self.z = agent._model.sample_z(num_envs, device=device)
        self.ids = torch.randperm(num_envs, device=device)[:n]
        self.rows = torch.arange(n, device=device)
        self.expert = torch.zeros(num_envs, 1, dtype=torch.bool, device=device)
        self.expert[self.ids] = True
        self.track_z = self.z.new_empty(n, self.length, self.z.shape[-1])
        self.track_heading = self.z.new_empty(n, self.length, 2)
        self.track_velocity = self.z.new_empty(n, self.length, 3)
        self.track_valid = self.expert.new_empty(n, self.length, 1)
        self.indices = None

    def _refresh(self, expert, rows):
        # Bound peak activation memory even when all environments start together.
        if not rows.numel():
            return
        for subset in rows.split(64):
            batch = expert.sample(subset.numel() * self.length, seq_length=self.length)
            shape = (subset.numel(), self.length, -1)
            heading = batch["heading_forward_xy"].reshape(shape)
            velocity = batch["reference_velocity_world"].reshape(shape)
            anchor = self.root_heading[self.ids[subset], None]
            self.track_z[subset] = _tracking_latents(
                self.agent._model, batch["next"]["observation"], subset.numel(), self.length
            )
            self.track_heading[subset] = align_world_vector(heading, heading[:, :1], anchor)
            self.track_velocity[subset] = align_world_vector(velocity, heading[:, :1], anchor)
            self.track_valid[subset] = batch["reference_velocity_valid"].reshape(shape)

    def _targets(self, indices):
        z = self.z.clone()
        heading = z.new_zeros(len(z), 2)
        velocity = z.new_zeros(len(z), 3)
        valid = torch.zeros_like(self.expert)
        z[self.ids] = self.track_z[self.rows, indices]
        heading[self.ids] = self.track_heading[self.rows, indices]
        velocity[self.ids] = self.track_velocity[self.rows, indices]
        valid[self.ids] = self.track_valid[self.rows, indices]
        return z, heading, velocity, valid

    @torch.no_grad()
    def before_step(self, obs, info, step_count, expert):
        cfg = self.agent.cfg.train
        self.root_heading = heading_xy(wxyz_to_xyzw(info["qpos"][:, 3:7]))
        count = step_count.flatten().long()
        indices = count[self.ids] % self.length
        if self.indices is None:
            refresh = self.rows
        else:
            refresh = (indices == 0).nonzero().flatten()
            update = (count % cfg.update_z_every_step == 0) & ~self.expert[:, 0]
            random_ids = update.nonzero().flatten()
            if random_ids.numel():
                if cfg.use_mix_rollout and not self.agent.z_buffer.empty():
                    z = self.agent.z_buffer.sample(len(random_ids), device=self.z.device)
                else:
                    z = self.agent._model.sample_z(len(random_ids), device=self.z.device)
                self.z[random_ids] = z
        self._refresh(expert, refresh)
        self.indices = indices
        self.z, heading, self.velocity, self.valid = self._targets(indices)
        obs.update(
            heading=heading_observation(self.root_heading, heading, self.expert),
            velocity_command=velocity_observation(self.velocity, self.root_heading, self.valid),
            velocity_target_yaw=world_to_yaw(info["qvel"][:, :3], self.root_heading),
        )
        return self.z

    @torch.no_grad()
    def after_step(self, data):
        """Use terminal states before auto-reset, and stop TD at expert boundaries."""
        following = data["next"]
        active = ~data["done"][0].bool()
        actual = following["qvel"][0, :, :3]
        root = heading_xy(wxyz_to_xyzw(following["qpos"][0, :, 3:7]))
        next_z, heading, velocity, valid = self._targets((self.indices + 1).clamp_max(self.length - 1))
        heading_valid = self.expert & active
        velocity_valid = self.valid & active
        continues = heading_valid.clone()
        continues[self.ids] &= (self.indices + 1 < self.length)[:, None]
        error = heading_observation(root, heading, heading_valid)
        following["observation"].update(
            heading=error[None],
            velocity_command=velocity_observation(velocity, root, valid & active)[None],
            velocity_target_yaw=world_to_yaw(actual, root)[None],
        )
        speed_error = torch.linalg.vector_norm(
            (actual[:, :2] - self.velocity[:, :2]) / self.agent.cfg.train.velocity_error_scale_mps,
            dim=-1, keepdim=True,
        )
        penalty = F.huber_loss(speed_error, torch.zeros_like(speed_error), reduction="none")
        data.setdefault("aux_rewards", {}).update(
            heading_valid=heading_valid[None],
            velocity_valid=velocity_valid[None],
            heading_context_continues=continues[None],
            heading_reward=-error[None, :, :1],
            velocity_reward=torch.where(velocity_valid, -penalty, 0.0)[None],
            root_heading_xy=self.root_heading[None],
            next_root_heading_xy=root[None],
        )
        return next_z
