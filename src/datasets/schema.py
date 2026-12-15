"""Unified sample schema and canonical camera/horizon conventions."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np


@dataclass
class CalibSample:
    """Standardized single-image camera calibration & horizon ground-truth sample.

    Canonical Coordinate Convention (OpenCV pinhole frame: +x right, +y down, +z forward):
      - `up_gt`: unit 3D vector u in S^2 pointing toward world zenith ("up") in camera coords.
        For a level camera (roll=0, pitch=0), up_gt = [0, -1, 0].
      - `pitch_gt_deg`: camera pitch in degrees (+ = looking up, horizon moves down in image).
        up_z = sin(pitch).
      - `roll_gt_deg`: camera roll in degrees (atan2(-up_x, -up_y)).
      - `K`: 3x3 pinhole intrinsic matrix [[fx, 0, cx], [0, fy, cy], [0, 0, 1]].
      - `vps_gt`: optional (3, 3) array whose rows are unit 3D vanishing-point directions
        in calibrated camera coordinates (for YorkUrbanDB Manhattan benchmark).
    """

    image_id: str
    dataset: str
    image_path: Path
    width: int
    height: int
    K: np.ndarray
    up_gt: np.ndarray
    roll_gt_deg: float
    pitch_gt_deg: float
    vps_gt: Optional[np.ndarray] = None
    R_gt: Optional[np.ndarray] = None
    scene_type: str = "unknown"
    meta: dict = field(default_factory=dict)


def up_vector_to_roll_pitch_deg(up: np.ndarray) -> tuple[float, float]:
    """Convert unit zenith/up vector (OpenCV coords: +x right, +y down, +z forward) to (roll, pitch) deg."""
    u = np.asarray(up, dtype=np.float64)
    norm = np.linalg.norm(u)
    if norm < 1e-12:
        return 0.0, 0.0
    u = u / norm
    pitch_rad = np.arcsin(np.clip(u[2], -1.0, 1.0))
    roll_rad = np.arctan2(-u[0], -u[1])
    return float(np.degrees(roll_rad)), float(np.degrees(pitch_rad))


def roll_pitch_deg_to_up_vector(roll_deg: float, pitch_deg: float) -> np.ndarray:
    """Convert (roll, pitch) in degrees to unit zenith/up vector in OpenCV camera coordinates."""
    r = np.radians(roll_deg)
    p = np.radians(pitch_deg)
    u = np.array(
        [-np.sin(r) * np.cos(p), -np.cos(r) * np.cos(p), np.sin(p)],
        dtype=np.float64,
    )
    return u / (np.linalg.norm(u) + 1e-12)


def default_intrinsic_matrix(width: int, height: int, focal_scale: float = 1.0) -> np.ndarray:
    """Construct uncalibrated pinhole prior K with f = focal_scale * max(W, H)."""
    f = float(focal_scale * max(width, height))
    return np.array(
        [[f, 0.0, width / 2.0], [0.0, f, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def scale_intrinsic_matrix(K: np.ndarray, scale_x: float, scale_y: float) -> np.ndarray:
    """Scale intrinsic matrix K after resizing image by (scale_x, scale_y)."""
    K_new = np.array(K, dtype=np.float64).copy()
    K_new[0, 0] *= scale_x
    K_new[0, 2] *= scale_x
    K_new[1, 1] *= scale_y
    K_new[1, 2] *= scale_y
    return K_new
