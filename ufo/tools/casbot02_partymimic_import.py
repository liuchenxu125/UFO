"""Convert Casbot02 SuperMimic compact.v1 to a UFO pickle without joining recordings."""

import argparse
import csv
import hashlib
import os
import tempfile
from pathlib import Path

import joblib
import numpy as np
import torch

from ufo.motion.formats import RobotStateMotion, robot_state_to_ufo_motion, validate_ufo_motion_dict
from ufo.tools.robot_config import load_robot_spec


def windows(n):
    """50 Hz, no overlap. Leave 252 frames for a full rollout wherever possible."""
    if n < 10:
        raise ValueError("Too few frames for an eight-step expert sequence and its successor")
    cuts = list(range(0, n, 500))
    cuts.append(n)
    # UFO omits the endpoint and samples an extra observation for the next state.
    # 501–503 frames can only support one 252-frame window without overlap.
    for i in range(len(cuts) - 2, 0, -1):
        cuts[i] = max(252, min(cuts[i], cuts[i + 1] - 252))
    return zip(cuts, cuts[1:])


def source_rows(path, pack, subset):
    """Use source precision only after checking the same 67 channels as SuperMimic."""
    with np.load(path, allow_pickle=False) as data:
        if data["joint_names"].tolist() != pack["joint_names"] or float(data["fps"].item()) != 50:
            raise ValueError(f"Joint order or frame rate mismatch in {path}")
        root = data["body_names"].tolist().index(pack["root_body"])
        rows = np.concatenate([
            data["body_pos_w"][:, root], data["body_quat_w"][:, root], data["joint_pos"],
            data["body_lin_vel_w"][:, root], data["body_ang_vel_w"][:, root], data["joint_vel"],
        ], axis=1).astype(np.float32, copy=False)
    if not np.array_equal(rows.astype(subset.dtype), subset):
        raise ValueError(f"FP32 source does not reproduce packed reference in {path}")
    return rows


def convert(source, output, config, npz_dir=None, manifest=None):
    spec = load_robot_spec(config)
    pack = torch.load(source, map_location="cpu", mmap=True, weights_only=True)
    if (pack["format"], pack["robot"], pack["root_body"], pack["fps"]) != (
        "supermimic.compact.v1", "casbot02", "base_link", 50
    ):
        raise ValueError("Expected a SuperMimic Casbot02 base_link library at 50 Hz")
    if (spec.name, spec.base_body, spec.root_quat_order, spec.coordinate_system, spec.dof_unit) != (
        "casbot02", "base_link", "xyzw", "z_up", "rad"
    ) or list(spec.control_joint_names) != pack["joint_names"]:
        raise ValueError("Robot state convention or joint order mismatch")
    names, starts, lengths = (pack[k] for k in ("names", "starts", "lengths"))
    ref = pack["ref"].numpy()
    if (not names or len(set(names)) != len(names) or len(names) != len(lengths)
            or ref.shape != (sum(lengths), 67) or starts != np.cumsum([0] + lengths[:-1]).tolist()):
        raise ValueError("Invalid recording index or tensor layout")
    groups = {}
    if manifest:
        if hashlib.sha256(manifest.read_bytes()).hexdigest() != pack["manifest_sha256"]:
            raise ValueError("Manifest digest does not match the supplied library")
        with manifest.open(encoding="utf-8-sig", newline="") as f:
            groups = {r["name"]: r["group"] for r in csv.DictReader(f) if r["keep"] in ("1", "true", "True")}
        if set(groups) != set(names):
            raise ValueError("Selected recordings do not match the manifest")
    report = output.with_suffix(".csv")
    if report.exists() or output.exists():
        raise FileExistsError(f"Refusing to overwrite {output} or {report}")
    output.parent.mkdir(parents=True, exist_ok=True)
    data, audit = {}, []
    for i, (name, start, length) in enumerate(zip(names, starts, lengths, strict=True), 1):
        if not name or Path(name).name != name:
            raise ValueError(f"Invalid recording name {name!r}")
        raw = ref[start:start + length]
        rows = source_rows(npz_dir / f"{name}.npz", pack, raw) if npz_dir else raw.astype(np.float32)
        if not np.isfinite(rows).all():
            raise ValueError(f"Nonfinite reference in {name}")
        quat = rows[:, [4, 5, 6, 3]]
        norm = np.linalg.norm(quat, axis=1, keepdims=True)
        if np.max(np.abs(norm - 1)) > 0.005:
            raise ValueError(f"Invalid WXYZ quaternion in {name}")
        quat /= norm
        for j, (lo, hi) in enumerate(windows(length)):
            key = f"{name}__clip{j:03d}"
            part = rows[lo:hi]
            metadata = dict(source_motion_key=name, source_total_frames=length, source_fps=50,
                            clip_start_frame=lo, clip_end_frame=hi, clip_seconds=10,
                            group=groups.get(name, ""), full_motion=False,
                            precision="verified_npz_fp32" if npz_dir else str(ref.dtype))
            motion = RobotStateMotion(key, part[:, :3], quat[lo:hi], part[:, 7:34], 50.0,
                                      joint_names=pack["joint_names"], source=source.stem, metadata=metadata)
            record = robot_state_to_ufo_motion(motion, spec)
            record["dof_vel"] = part[:, 40:67].copy()
            data[key] = record
            audit.append(dict(motion_key=key, group=metadata["group"], source=name, start=lo, end=hi,
                              frames=hi-lo, min_root_z=part[:, 2].min(), max_root_z=part[:, 2].max(),
                              below_zero_frames=int((part[:, 2] < 0).sum()),
                              max_abs_joint_speed=np.abs(part[:, 40:67]).max()))
        if i % 1000 == 0:
            print(f"{i}/{len(names)} recordings, {len(data)} clips", flush=True)
    validate_ufo_motion_dict(data, source.stem)
    if sum(len(m["pose_aa"]) for m in data.values()) != len(ref):
        raise ValueError("Incorrect output frame count")
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        target = Path(tmp) / output.name
        joblib.dump(data, target, compress=0, protocol=5)
        with (Path(tmp) / report.name).open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=audit[0].keys())
            writer.writeheader()
            writer.writerows(audit)
        os.link(target, output)
        os.link(Path(tmp) / report.name, report)
    print(f"{len(names)} recordings, {len(data)} clips, {len(ref)} frames -> {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/robots/casbot02.yaml"))
    parser.add_argument("--npz-dir", type=Path, help="Optional original FP32 files verified against the compact library")
    parser.add_argument("--manifest", type=Path, help="Original selection CSV for motion groups")
    convert(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
