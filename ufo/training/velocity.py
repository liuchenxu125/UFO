"""RP1-UFO motion-conditioned rollout with optional independent joystick lanes.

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
        lanes = torch.randperm(num_envs, device=device)
        self.ids = lanes[:n]
        self.rows = torch.arange(n, device=device)
        self.expert = torch.zeros(num_envs, 1, dtype=torch.bool, device=device)
        self.expert[self.ids] = True
        self.conditioned = self.expert
        self.command_cfg = getattr(cfg, "command_rollout", None)
        self.commands = None
        if self.command_cfg is not None:
            n_command = max(1, round(num_envs * self.command_cfg.percentage))
            if n < 2 or n + n_command >= num_envs:
                raise ValueError("Command training requires at least one environment in each of the four groups")
            self.n_amp = max(1, round(n * 0.1))
            self.command_ids = lanes[n:n+n_command]
            self.conditioned = self.expert.clone()
            self.conditioned[self.command_ids] = True
            self.counts = dict(kinora=n-self.n_amp, amp=self.n_amp, random_z=num_envs-n-n_command,
                               command=n_command)
        self.track_z = self.z.new_empty(n, self.length, self.z.shape[-1])
        self.track_heading = self.z.new_empty(n, self.length, 2)
        self.track_velocity = self.z.new_empty(n, self.length, 3)
        self.track_valid = self.expert.new_empty(n, self.length, 1)
        self.indices = None

    def prepare_commands(self, env):
        from ufo.training.command_gaits import prepare_command_gaits
        from ufo.training.velocity_command import CommandSegments

        source = env._motion_lib._motion_source_ids
        self.motion_masks = (source == 0, source == 1)
        self.commands = CommandSegments(self.agent._model, self.command_ids, self.command_cfg,
                                        prepare_command_gaits(env), env.dt)

    def _refresh(self, expert, rows):
        if self.command_cfg is None:
            self._refresh_source(expert, rows)
            return
        # Fix the lane split even for asynchronous resets, while retaining each
        # source's EMD distribution for the newly drawn segments.
        amp = rows >= len(self.ids) - self.n_amp
        self._refresh_source(expert, rows[~amp], motion_mask=self.motion_masks[0])
        self._refresh_source(expert, rows[amp], motion_mask=self.motion_masks[1])

    def _refresh_source(self, expert, rows, **sampling):
        # Bound peak activation memory even when all environments start together.
        if not rows.numel():
            return
        for subset in rows.split(64):
            batch = expert.sample(subset.numel() * self.length, seq_length=self.length, **sampling)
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

    def _targets(self, indices, root, *, following=False):
        z = self.z.clone()
        heading = z.new_zeros(len(z), 2)
        velocity = z.new_zeros(len(z), 3)
        valid = torch.zeros_like(self.expert)
        z[self.ids] = self.track_z[self.rows, indices]
        heading[self.ids] = self.track_heading[self.rows, indices]
        velocity[self.ids] = self.track_velocity[self.rows, indices]
        valid[self.ids] = self.track_valid[self.rows, indices]
        if self.commands is not None:
            ids = self.command_ids
            gait_z, gait_heading, local_velocity = self.commands.targets(following=following)
            z[ids] = gait_z
            heading[ids] = gait_heading
            # Unlike a recorded world path, the joystick command stays in the
            # current pelvis frame as the robot turns. Retain world velocity for reward.
            c, s = root[ids].unbind(-1)
            velocity[ids] = world_to_yaw(local_velocity, torch.stack((c, -s), dim=-1))
            valid[ids] = True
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
            update = (count % cfg.update_z_every_step == 0) & ~self.conditioned[:, 0]
            random_ids = update.nonzero().flatten()
            if random_ids.numel():
                if cfg.use_mix_rollout and not self.agent.z_buffer.empty():
                    z = self.agent.z_buffer.sample(len(random_ids), device=self.z.device)
                else:
                    z = self.agent._model.sample_z(len(random_ids), device=self.z.device)
                self.z[random_ids] = z
        if self.command_cfg is not None:
            if self.commands is None:
                raise RuntimeError("Prepare AMP command gaits before collecting transitions")
            self.commands.advance(count, self.root_heading)
        self._refresh(expert, refresh)
        self.indices = indices
        self.z, heading, self.velocity, self.valid = self._targets(indices, self.root_heading)
        self.heading = heading
        obs.update(
            heading=heading_observation(self.root_heading, heading, self.conditioned),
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
        next_z, heading, velocity, valid = self._targets(
            (self.indices + 1).clamp_max(self.length - 1), root, following=True
        )
        heading_valid = self.conditioned & active
        velocity_valid = self.valid & active
        continues = heading_valid.clone()
        continues[self.ids] &= (self.indices + 1 < self.length)[:, None]
        error = heading_observation(root, heading, heading_valid)
        reward = -error[:, :1]
        if self.commands is not None:
            ids = self.command_ids
            continues[ids] &= (self.commands.indices + 1 < self.commands.length)[:, None]
            # The angular target already includes this tick's commanded yaw
            # advance. Score the issued target, not next tick's new command.
            issued_error = heading_observation(root[ids], self.heading[ids], heading_valid[ids])
            reward[ids] = -issued_error[:, :1]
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
        if self.commands is not None:
            self.commands.record(speed_error[ids] * self.agent.cfg.train.velocity_error_scale_mps,
                                 issued_error, velocity_valid[ids])
        data.setdefault("aux_rewards", {}).update(
            heading_valid=heading_valid[None],
            velocity_valid=velocity_valid[None],
            heading_context_continues=continues[None],
            heading_reward=reward[None],
            velocity_reward=torch.where(velocity_valid, -penalty, 0.0)[None],
            root_heading_xy=self.root_heading[None],
            next_root_heading_xy=root[None],
        )
        return next_z
