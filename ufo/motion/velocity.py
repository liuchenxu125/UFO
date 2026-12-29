"""Reference and robot motion in the yaw frame, shared by training and Tracking.

Conventions follow RP1-UFO (zerojuhao/roboparty_train, 7831daa). UFO motion
quaternions are xyzw. All velocities are SI units at the root link origin.
"""

import torch
import torch.nn.functional as F


def heading_xy(quat_xyzw: torch.Tensor) -> torch.Tensor:
    """Horizontal projection of the base's local positive X axis."""
    x, y, z, w = quat_xyzw.unbind(-1)
    forward = torch.stack((1 - 2 * (y.square() + z.square()), 2 * (x * y + z * w)), dim=-1)
    return F.normalize(forward, dim=-1, eps=1e-6)


def world_to_yaw(vector_xy, heading):
    """Rotate horizontal components into the current heading frame, preserving Z."""
    c, s = F.normalize(heading, dim=-1, eps=1e-6).unbind(-1)
    x, y = vector_xy[..., :2].unbind(-1)
    xy = torch.stack((c * x + s * y, c * y - s * x), dim=-1)
    if vector_xy.shape[-1] == 2:
        return xy
    return torch.cat((xy, vector_xy[..., 2:].expand_as(xy[..., :1])), dim=-1)


def align_world_vector(vector_xy, reference_heading_xy, target_heading_xy):
    """Use one fixed yaw offset per expert segment, never realign on every step."""
    local = world_to_yaw(vector_xy, reference_heading_xy)
    c, s = target_heading_xy.unbind(-1)
    return world_to_yaw(local, torch.stack((c, -s), dim=-1))


def heading_observation(current_heading_xy, target_heading_xy, valid):
    """[1 - cos(error), sin(error)], zero if no heading is requested."""
    current_norm = current_heading_xy.norm(dim=-1, keepdim=True)
    target_norm = target_heading_xy.norm(dim=-1, keepdim=True)
    c = current_heading_xy / current_norm.clamp_min(1e-6)
    t = target_heading_xy / target_norm.clamp_min(1e-6)
    cos = (c * t).sum(dim=-1, keepdim=True).clamp(-1, 1)
    sin = c[..., :1] * t[..., 1:] - c[..., 1:] * t[..., :1]
    encoded = torch.cat((1 - cos, sin), dim=-1)
    ok = (current_norm > 1e-6) & (target_norm > 1e-6) & current_norm.isfinite() & target_norm.isfinite()
    return torch.where(valid.bool().reshape(ok.shape) & ok, encoded, 0.0)


def velocity_observation(target_world_xy, current_heading_xy, valid):
    """[vx, vy, vz, valid]. A valid standstill differs from a missing command."""
    local = world_to_yaw(target_world_xy, current_heading_xy)
    mask = valid.bool().reshape(*local.shape[:-1], 1)
    return torch.cat((torch.where(mask, local, 0.0), mask.to(local.dtype)), dim=-1)
