"""Build Scheme C command references once from the in-memory Casbot02 AMP8 clips.

These are raw backward-network inputs, not frozen latents. Re-encode with the
current training network when refreshing command trajectories.
"""

import xml.etree.ElementTree as ET

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from ufo.motion.reference import _motion_observations

# Scheme C's 50 Hz full-recording coordinates and left-swing phase offsets.
GAIT_KEYS = ("slow", "forward1", "forward2", "back", "left", "right", "turn_left", "turn_right")
GAIT_LENGTHS = (75, 64, 62, 65, 60, 60, 62, 62)
GAIT_SPEEDS = (
    0.20833333333333273, 0.41495702454572636, 0.8070643901962811, -0.4868111842069531,
    0.2247630979331879, -0.22476360965756764, 0.742838115090423, -0.7428108702279999,
)
_STARTS = (143, 418, 573, 185, 348, 349, 300, 300)
_PHASES = (0, 40, 39, 46, 13, 44, 2, 32)
_AXES = (0, 0, 0, 0, 1, 1, 2, 2)
_PAD = 10  # More than the FK velocity filter's half width.


def _amp_recordings(env):
    """Reassemble the original recordings without changing expert sampling."""
    lib = env._motion_lib
    groups = {"amp_" + name: [] for name in GAIT_KEYS}
    for source, clip in zip(lib._motion_source_ids_np, lib._motion_data_list):
        if source != 1:
            continue
        meta = clip.get("metadata", {}) if isinstance(clip, dict) else {}
        key = meta.get("source_motion_key")
        if key not in groups:
            raise ValueError("Command training needs the Casbot02 AMP8 training PKL as the second source")
        if clip.get("fps") != 50 or meta.get("root_quat_order") != "xyzw":
            raise ValueError(f"{key} requires 50 Hz and xyzw root quaternions")
        if tuple(clip.get("joint_names", ())) != tuple(env.config.robot.dof_names):
            raise ValueError(f"{key} has an incompatible joint order")
        groups[key].append(clip)

    for name, parts in groups.items():
        if not parts:
            raise ValueError(f"AMP8 is missing {name}")
        parts.sort(key=lambda p: p["metadata"]["clip_start_frame"])
        end = 0
        for clip in parts:
            meta = clip["metadata"]
            n = len(clip["dof_pos"])
            if (meta.get("clip_start_frame") != end or meta.get("clip_end_frame") != end + n
                    or np.shape(clip["dof_pos"]) != (n, 27) or np.shape(clip["root_trans_offset"]) != (n, 3)
                    or np.shape(clip["root_quat"]) != (n, 4)):
                raise ValueError(f"Broken AMP8 clip sequence or shape for {name}")
            end += n
        if end != parts[0]["metadata"].get("source_total_frames"):
            raise ValueError(f"Incomplete AMP8 recording for {name}")
        pos, quat, dof = (np.concatenate([p[k] for p in parts]) for k in ("root_trans_offset", "root_quat", "dof_pos"))
        rpy = Rotation.from_quat(quat).as_euler("xyz")
        rpy[:, 2] = np.unwrap(rpy[:, 2])
        yield np.column_stack((pos, rpy, dof))


def _padded_stride(values, i):
    """Blend across the seam after aligning the next stride in the ground plane."""
    start, length = _STARTS[i], GAIT_LENGTHS[i]
    end = start + length
    if end + 5 >= len(values) or not np.isfinite(values).all():
        raise ValueError(f"Invalid AMP8 data for {GAIT_KEYS[i]}")
    delta = values[end, [0, 1, 5]] - values[start, [0, 1, 5]]
    if not np.isclose(delta[_AXES[i]] * 50 / length, GAIT_SPEEDS[i], atol=1e-4):
        raise ValueError(f"AMP8 stride speed mismatch for {GAIT_KEYS[i]}")

    def shift(frames, direction):
        a, b = (start, end) if direction > 0 else (end, start)
        angle = direction * delta[2]
        c, s = np.cos(angle), np.sin(angle)
        result = frames.copy()
        result[:, :2] = (frames[:, :2] - values[a, :2]) @ np.array([[c, s], [-s, c]]) + values[b, :2]
        result[:, 5] += angle
        return result

    stride = values[start:end].copy()
    k = np.arange(-5, 6)
    alpha = (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, len(k))))[:, None]
    seam = (1 - alpha) * shift(values[end + k], -1) + alpha * values[start + k]
    seam[k < 0] = shift(seam[k < 0], 1)
    stride[k] = seam
    # Differentiate through continuous position and yaw even on turning gaits.
    extended = np.vstack((shift(stride, -1), stride, shift(stride, 1)))
    first = length + _PHASES[i]
    return extended[first - _PAD:first + length + _PAD]


@torch.no_grad()
def prepare_command_gaits(env) -> dict[str, torch.Tensor]:
    """Return the nominal standing pose and 510 phased gait frames on env.device."""
    if not np.isclose(env.dt, 0.02) or not env.config.obs.use_obs_filter:
        raise ValueError("AMP8 command gaits require the 50 Hz Casbot02 observation layout")
    fk = env._motion_lib.kinematics
    # Use the training robot's hinge axes, including its two fixed head bodies.
    joints = ET.parse(fk.mjcf_file).findall("./worldbody//body/joint")
    if ([j.get("name") for j in joints] != list(env.config.robot.dof_names)
            or fk.num_dof != 27 or fk.num_bodies_augment != 30):
        raise ValueError("AMP8 command gaits require the Casbot02 27-DoF training XML")
    axes = np.stack([np.fromstring(j.get("axis", "0 0 1"), sep=" ") for j in joints])
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    initial = env.config.robot.init_state
    nominal = env.default_dof_pos[0]
    stand = np.r_[list(initial.pos), Rotation.from_quat(initial.rot).as_euler("xyz"), nominal.cpu().numpy()]
    # Repeated standing frames give zero linear, angular and joint velocities.
    sequences = [np.tile(stand, (2 * _PAD + 1, 1))]
    sequences.extend(_padded_stride(values, i) for i, values in enumerate(_amp_recordings(env)))
    states = []
    for values in sequences:
        pose = np.zeros((len(values), fk.num_bodies, 3), dtype=np.float32)
        pose[:, 0] = Rotation.from_euler("xyz", values[:, 3:6]).as_rotvec()
        pose[:, fk.actuated_joints_idx] = values[:, 6:, None] * axes
        position = torch.as_tensor(values[:, :3], dtype=torch.float32)
        motion = fk.fk_batch(torch.from_numpy(pose)[None], position[None], dt=env.dt)
        dof = torch.as_tensor(values[:, 6:], dtype=torch.float32)
        states.append({
            "rg_pos_t": motion.global_translation[0],
            "rg_rot_t": motion.global_rotation[0],
            "body_vel_t": motion.global_velocity[0],
            "body_ang_vel_t": motion.global_angular_velocity[0],
            "dof_pos": dof,
            "dof_vel": torch.gradient(dof, dim=0)[0] / env.dt,
        })
    batch = {key: torch.cat([part[key][_PAD:-_PAD] for part in states]).to(env.device) for key in states[0]}
    state, privileged = _motion_observations(
        env, batch, batch["dof_pos"] - nominal, root_height_obs=env.config.obs.root_height_obs, use_obs_filter=True,
    )
    return {"state": state, "last_action": torch.zeros_like(batch["dof_pos"]), "privileged_state": privileged}
