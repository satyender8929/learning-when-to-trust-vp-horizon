"""Loader for the York Urban Line Segment Database (YorkUrbanDB, Denis et al. ECCV 2008)."""

from __future__ import annotations

from pathlib import Path
from typing import List

import cv2
import numpy as np
import scipy.io as sio

from .schema import CalibSample, up_vector_to_roll_pitch_deg


def load_york_urban(data_root: Path) -> List[CalibSample]:
    """Load all 102 calibrated images from YorkUrbanDB with orthogonal Manhattan VPs & horizon GT."""
    base = Path(data_root) / "york_urban"
    if (base / "YorkUrbanDB").is_dir():
        base = base / "YorkUrbanDB"

    cam_path = base / "cameraParameters.mat"
    if not cam_path.exists():
        raise FileNotFoundError(f"YorkUrbanDB cameraParameters.mat not found in {base}")

    cam = sio.loadmat(cam_path)
    focal_px = float(cam["focal"].item() / cam["pixelSize"].item())
    cx, cy = [float(v) for v in cam["pp"].ravel()[:2]]
    # MATLAB 1-indexed principal point -> 0-indexed pixel coordinate
    K_base = np.array(
        [[focal_px, 0.0, cx - 1.0], [0.0, focal_px, cy - 1.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )

    samples: List[CalibSample] = []
    for sub in sorted(base.iterdir()):
        if not sub.is_dir():
            continue
        img_id = sub.name
        img_path = sub / f"{img_id}.jpg"
        vp_orth_path = sub / f"{img_id}GroundTruthVP_Orthogonal_CamParams.mat"
        if not img_path.exists() or not vp_orth_path.exists():
            continue

        # Read image dimensions cleanly without decoding full array if possible, else cv2
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        height, width = img.shape[:2]

        # YorkUrbanDB stores VPs as 3x3 columns in (+x right, +y UP, +z forward).
        # Convert to canonical OpenCV coords (+x right, +y DOWN, +z forward) by flipping Y.
        vp_orth_mat = sio.loadmat(vp_orth_path)["vp_orthogonal"]
        vps_cols = vp_orth_mat.astype(np.float64).copy()
        vps_cols[1, :] *= -1.0  # flip Y axis to OpenCV +y down

        # Normalize columns to unit vectors
        for c in range(3):
            n = np.linalg.norm(vps_cols[:, c])
            if n > 1e-12:
                vps_cols[:, c] /= n

        # Identify vertical (zenith) VP: column with largest |y| component
        vert_idx = int(np.argmax(np.abs(vps_cols[1, :])))
        up_gt = vps_cols[:, vert_idx].copy()
        # Canonical zenith points UP (negative y in OpenCV coords)
        if up_gt[1] > 0:
            up_gt = -up_gt
        up_gt = up_gt / (np.linalg.norm(up_gt) + 1e-12)

        roll_deg, pitch_deg = up_vector_to_roll_pitch_deg(up_gt)

        # Store VPs as (3, 3) rows: [up_gt, h1, h2]
        horiz_idxs = [i for i in range(3) if i != vert_idx]
        vps_gt = np.stack(
            [up_gt, vps_cols[:, horiz_idxs[0]], vps_cols[:, horiz_idxs[1]]], axis=0
        )

        # Build right-handed rotation matrix R_gt (rows = Manhattan axes in cam coords)
        R_gt = vps_gt.copy()
        if np.linalg.det(R_gt) < 0:
            R_gt[2] = -R_gt[2]

        samples.append(
            CalibSample(
                image_id=img_id,
                dataset="york_urban",
                image_path=img_path,
                width=width,
                height=height,
                K=K_base.copy(),
                up_gt=up_gt,
                roll_gt_deg=roll_deg,
                pitch_gt_deg=pitch_deg,
                vps_gt=vps_gt,
                R_gt=R_gt,
                scene_type="urban_manhattan",
            )
        )

    return samples
