"""Policy-frame motor commands and physics-substep joint force randomization."""

from dataclasses import dataclass
from math import isfinite

import torch
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg


class PolicyActionDelay:
    """One lag for all joints of each environment, held until its next reset."""

    def __init__(self, step_range, actions: torch.Tensor):
        if len(step_range) != 2 or any(type(value) is not int for value in step_range):
            raise ValueError("ctrl_delay_step_range must contain two integers")
        self.min_steps, self.max_steps = step_range
        if not 0 <= self.min_steps <= self.max_steps:
            raise ValueError("ctrl_delay_step_range must satisfy 0 <= min <= max")
        self.history = actions.new_zeros((self.max_steps + 1, *actions.shape))
        self.env_ids = torch.arange(actions.shape[0], device=actions.device)
        self.lags = torch.empty_like(self.env_ids)
        self.write_slot = 0
        self.reset(self.env_ids)

    def reset(self, env_ids: torch.Tensor) -> None:
        self.lags[env_ids] = torch.randint(
            self.min_steps, self.max_steps + 1, env_ids.shape, device=self.lags.device
        )
        self.history[:, env_ids] = 0

    def push(self, actions: torch.Tensor) -> torch.Tensor:
        self.history[self.write_slot].copy_(actions)
        read_slots = (self.write_slot - self.lags) % len(self.history)
        self.write_slot = (self.write_slot + 1) % len(self.history)
        return self.history[read_slots, self.env_ids]


@dataclass(kw_only=True)
class VelocityFeedforwardActionCfg(JointPositionActionCfg):
    gains: dict[str, float]

    def build(self, env):
        return VelocityFeedforwardAction(self, env)


class VelocityFeedforwardAction(JointPositionAction):
    """Differentiate position targets once per policy step, before motor delay."""

    def __init__(self, cfg: VelocityFeedforwardActionCfg, env):
        super().__init__(cfg, env)
        self._gain_per_second = self.raw_action.new_tensor([cfg.gains[name] for name in self.target_names]) / env.step_dt
        self._prev_target = torch.zeros_like(self.raw_action)
        self._velocity_target = torch.zeros_like(self.raw_action)
        self._has_previous = torch.zeros_like(self.raw_action[:, :1], dtype=torch.bool)

    def process_actions(self, actions: torch.Tensor) -> None:
        super().process_actions(actions)
        # These are scaled, offset and clipped joint angles, in radians.
        self._velocity_target.copy_(torch.where(
            self._has_previous, (self._processed_actions - self._prev_target) * self._gain_per_second, 0.0
        ))
        self._prev_target.copy_(self._processed_actions)
        self._has_previous.fill_(True)

    def apply_actions(self) -> None:
        super().apply_actions()
        self._entity.set_joint_velocity_target(self._velocity_target, joint_ids=self.target_ids)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        super().reset(env_ids)
        rows = slice(None) if env_ids is None else env_ids
        self._has_previous[rows] = False
        self._prev_target[rows] = 0
        self._velocity_target[rows] = 0


@dataclass(kw_only=True)
class TorqueRfiActionCfg(JointPositionActionCfg):
    effort_limits: dict[str, float]
    rfi_lim: float

    def build(self, env):
        return TorqueRfiAction(self, env)


class TorqueRfiAction(JointPositionAction):
    """Apply an independent external torque to each controlled DoF every physics step."""

    def __init__(self, cfg: TorqueRfiActionCfg, env):
        super().__init__(cfg, env)
        fraction = cfg.rfi_lim
        if not isfinite(fraction) or not 0 <= fraction <= 1:
            raise ValueError("rfi_lim must be a finite fraction between zero and one")
        limits = [cfg.effort_limits[name] for name in self.target_names]
        if not all(isfinite(limit) and limit > 0 for limit in limits):
            raise ValueError("RFI effort limits must be finite and positive")
        self._amplitude = torch.tensor(limits, device=env.device, dtype=torch.float32) * fraction
        self._force_ids = self._entity.indexing.joint_v_adr[self.target_ids]
        self._noise = torch.empty_like(self.raw_action)

    def apply_actions(self) -> None:
        super().apply_actions()
        self._noise.uniform_(-1, 1).mul_(self._amplitude)
        self._env.sim.data.qfrc_applied[:, self._force_ids] = self._noise

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        super().reset(env_ids)
        rows = slice(None) if env_ids is None else env_ids
        if isinstance(rows, torch.Tensor):
            rows = rows[:, None]
        self._env.sim.data.qfrc_applied[rows, self._force_ids] = 0
