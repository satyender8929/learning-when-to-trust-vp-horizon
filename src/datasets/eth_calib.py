"""Loader for ETH Zurich GeoCalib ECCV 2024 evaluation datasets (LaMAR2k and MegaDepth2k)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
import pandas as pd

from .schema import CalibSample, roll_pitch_deg_to_up_vector


def load_eth_calib_dataset(
    data_root: Path,
    name: str,
    max_samples: Optional[int] = None,
    seed: int = 42,
) -> List[CalibSample]:
    """Load `lamar2k` or `megadepth2k` from ETH Zurich GeoCalib format (`images.csv` + `images/`).

    CSV columns: fname, roll (rad), pitch (rad), vfov (rad), height, width
    Sign convention verified empirically against classical VP geometry:
      roll_deg  = +degrees(roll)
      pitch_deg = +degrees(pitch)
      f_px      = (height / 2) / tan(vfov / 2)
    """
    base = Path(data_root) / name
    csv_path = base / "images.csv"
    img_dir = base / "images"
    if not csv_path.exists():
        raise FileNotFoundError(f"Expected {csv_path} for dataset '{name}'")

    df = pd.read_csv(csv_path)
    if max_samples is not None and len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=seed).sort_index()

    scene_label = "ar_smartphone" if "lamar" in name.lower() else "outdoor_sfm_wild"
    samples: List[CalibSample] = []

    for idx, row in df.iterrows():
        fname = str(row["fname"]).strip()
        img_path = img_dir / fname
        if not img_path.exists():
            continue

        # Prefer CSV width/height if valid, verify on read during processing
        w = int(round(float(row["width"])))
        h = int(round(float(row["height"])))
        vfov = float(row["vfov"])
        if vfov <= 1e-4 or vfov >= np.pi - 1e-4:
            continue

        f_px = (float(h) / 2.0) / np.tan(vfov / 2.0)
        K = np.array(
            [[f_px, 0.0, float(w) / 2.0], [0.0, f_px, float(h) / 2.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

        roll_deg = float(np.degrees(float(row["roll"])))
        pitch_deg = float(np.degrees(float(row["pitch"])))
        up_gt = roll_pitch_deg_to_up_vector(roll_deg, pitch_deg)

        samples.append(
            CalibSample(
                image_id=Path(fname).stem,
                dataset=name,
                image_path=img_path,
                width=w,
                height=h,
                K=K,
                up_gt=up_gt,
                roll_gt_deg=roll_deg,
                pitch_gt_deg=pitch_deg,
                scene_type=scene_label,
                meta={"vfov_rad": vfov, "csv_index": int(idx)},
            )
        )

    return samples
