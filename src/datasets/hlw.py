"""Drop-in adapter for Horizon Lines in the Wild (HLW, Workman et al. BMVC 2016).

HLW requires submitting an academic access form to MVRL (WashU). Once obtained, place
the dataset under `data/hlw/` with `images/` and `split/*.csv` (columns: filename, x1, y1, x2, y2)
and this loader converts HLW horizon endpoints directly into canonical `CalibSample` objects.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import List

import cv2
import numpy as np

from .schema import CalibSample, default_intrinsic_matrix, up_vector_to_roll_pitch_deg


def load_hlw(data_root: Path, split: str = "test") -> List[CalibSample]:
    """Load HLW split if present on disk."""
    base = Path(data_root) / "hlw"
    csv_path = base / "split" / f"{split}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"HLW dataset not found at {csv_path}. HLW requires manual request from "
            "https://mvrl.cse.wustl.edu/datasets/hlw/ — use MegaDepth2k + LaMAR2k for immediate runs."
        )

    samples: List[CalibSample] = []
    with open(csv_path, "r", newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row or row[0].startswith("#") or row[0].lower() == "filename":
                continue
            rel_img = row[0].strip()
            x1, y1, x2, y2 = [float(v) for v in row[1:5]]
            img_path = base / "images" / rel_img
            if not img_path.exists():
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]
            K = default_intrinsic_matrix(w, h, focal_scale=1.0)
            # Horizon line l = p1 x p2 -> zenith u = normalize(K^T l)
            p1 = np.array([x1, y1, 1.0], dtype=np.float64)
            p2 = np.array([x2, y2, 1.0], dtype=np.float64)
            line = np.cross(p1, p2)
            up = K.T @ line
            up /= np.linalg.norm(up) + 1e-12
            if up[1] > 0:
                up = -up
            roll_deg, pitch_deg = up_vector_to_roll_pitch_deg(up)
            samples.append(
                CalibSample(
                    image_id=Path(rel_img).stem,
                    dataset="hlw",
                    image_path=img_path,
                    width=w,
                    height=h,
                    K=K,
                    up_gt=up,
                    roll_gt_deg=roll_deg,
                    pitch_gt_deg=pitch_deg,
                    scene_type="in_the_wild",
                )
            )
    return samples
