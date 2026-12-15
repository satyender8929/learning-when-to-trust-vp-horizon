#!/usr/bin/env python3
"""
Interactive Live AR Single-Image Demo:
Runs Classical V3 -> 45 Diagnostic Features -> Calibrated Failure Gate -> Conditional GeoCalib Fallback
on ANY user-provided RGB image, outputting an AR 3D ground-plane & virtual cube overlay.

Usage:
  .venv/bin/python scripts/demo_single_image.py --image path/to/photo.jpg --out ar_result.png --threshold 0.45
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TORCH_HOME", str(ROOT / ".cache" / "torch"))

from src.ar_demo.ar_overlay import render_ar_scene
from src.classical.line_detector import detect_lines_canny_hough
from src.classical.ransac_vp import estimate_vp_and_horizon
from src.datasets.schema import default_intrinsic_matrix, scale_intrinsic_matrix
from src.learning.failure_predictor import build_model_suite, fit_calibrated_model
from src.learning.features import ALL_FEATURE_NAMES, extract_features


def load_or_train_gate(results_root: Path):
    """Load cached calibrated gate model or train fast on saved LaMAR2k features (<2 s)."""
    ckpt = results_root / "calibrated_gate_model.pkl"
    if ckpt.exists():
        with open(ckpt, "rb") as f:
            return pickle.load(f)

    csv_path = results_root / "classical_features_lamar2k.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Run classical benchmark first ({csv_path} not found).")
    df = pd.read_csv(csv_path)
    y = (df["horizon_err"].to_numpy() > 0.05).astype(int)
    e = df["horizon_err"].to_numpy()
    n_tr = int(0.70 * len(df))
    est, is_reg = build_model_suite(seed=42)["calibrated_ensemble"]
    fm = fit_calibrated_model(
        "calibrated_ensemble", est, is_reg, df.iloc[:n_tr], y[:n_tr], e[:n_tr], df.iloc[n_tr:], y[n_tr:], ALL_FEATURE_NAMES
    )
    with open(ckpt, "wb") as f:
        pickle.dump(fm, f)
    return fm


def main() -> int:
    parser = argparse.ArgumentParser(description="Live AR Single-Image Gated Horizon & Gravity Demo.")
    parser.add_argument("--image", type=Path, required=True, help="Path to input RGB photo.")
    parser.add_argument("--out", type=Path, default=ROOT / "figures" / "ar_demo" / "live_demo_out.png")
    parser.add_argument("--threshold", type=float, default=0.45, help="Failure probability threshold for GeoCalib fallback.")
    parser.add_argument("--vfov-deg", type=float, default=0.0, help="Optional known vertical FoV (deg); 0 uses f=max(W,H).")
    parser.add_argument("--abstain-only", action="store_true", help="Do not invoke GeoCalib; report low confidence instead.")
    args = parser.parse_args()

    img = cv2.imread(str(args.image))
    if img is None:
        raise FileNotFoundError(f"Could not read image: {args.image}")

    h, w = img.shape[:2]
    if args.vfov_deg > 0:
        f_px = (h / 2.0) / np.tan(np.radians(args.vfov_deg) / 2.0)
        K = np.array([[f_px, 0.0, w / 2.0], [0.0, f_px, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    else:
        K = default_intrinsic_matrix(w, h, focal_scale=1.0)

    # 1. Fast Classical V3
    det = detect_lines_canny_hough(img, max_dim=640)
    K_work = scale_intrinsic_matrix(K, det.scale_x, det.scale_y)
    est = estimate_vp_and_horizon(det, K_work, variant="irls_full", compute_bootstrap=True)
    feats = extract_features(det, est)

    # 2. Calibrated Failure Predictor
    t_g0 = time.perf_counter()
    gate_model = load_or_train_gate(ROOT / "results")
    p_fail = float(gate_model.predict_calibrated(pd.DataFrame([feats]), "platt")[0])
    gate_ms = (time.perf_counter() - t_g0) * 1000.0

    print(f"Image: {args.image.name} ({w}x{h}) | Detected lines: {len(det.segments)}")
    print(f"Classical V3: roll={est.roll_pred_deg:+.2f} deg, pitch={est.pitch_pred_deg:+.2f} deg ({est.total_time_ms:.1f} ms)")
    print(f"Calibrated Failure Probability p_fail = {p_fail:.3f} (threshold={args.threshold:.2f}, gate={gate_ms:.2f} ms)")

    # 3. Gated Decision
    if p_fail <= args.threshold:
        print("Decision: TRUST CLASSICAL (fast AR path, skipping GeoCalib!)")
        up_final = est.up_pred
        K_final = K
        status = f"TRUSTED CLASSICAL (p_fail={p_fail:.2f}) | {est.total_time_ms:.0f} ms"
        sub = f"Roll={est.roll_pred_deg:+.1f} deg, Pitch={est.pitch_pred_deg:+.1f} deg | {len(det.segments)} lines"
        accent = (55, 215, 115)
        show_obj = True
    elif args.abstain_only:
        print("Decision: ABSTAIN (low geometric confidence; hold IMU / alert AR user)")
        up_final = est.up_pred
        K_final = K
        status = f"LOW CONFIDENCE ABSTAIN (p_fail={p_fail:.2f})"
        sub = "Insufficient geometric consensus — holding prior / requesting steady view"
        accent = (40, 140, 245)
        show_obj = False
    else:
        print("Decision: REJECT CLASSICAL -> Invoking GeoCalib deep fallback...")
        from src.baselines.geocalib_wrapper import GeoCalibRunner
        runner = GeoCalibRunner(weights="pinhole", device="auto")
        gpred = runner.predict_bgr(img, max_dim=640)
        up_final = gpred.up_pred
        K_final = gpred.K_pred if args.vfov_deg <= 0 else K
        tot_ms = est.total_time_ms + gate_ms + gpred.latency_ms
        print(f"GeoCalib Fallback: roll={gpred.roll_pred_deg:+.2f} deg, pitch={gpred.pitch_pred_deg:+.2f} deg ({gpred.latency_ms:.0f} ms)")
        status = f"FALLBACK -> GEOCALIB (p_fail={p_fail:.2f}) | {tot_ms:.0f} ms"
        sub = f"Roll={gpred.roll_pred_deg:+.1f} deg, Pitch={gpred.pitch_pred_deg:+.1f} deg (Classical Rejected)"
        accent = (245, 195, 50)
        show_obj = True

    vis_scale = min(1.0, 960.0 / max(w, h))
    img_vis = cv2.resize(img, (int(round(w * vis_scale)), int(round(h * vis_scale))), interpolation=cv2.INTER_AREA)
    K_vis = scale_intrinsic_matrix(K_final, img_vis.shape[1] / w, img_vis.shape[0] / h)
    rendered = render_ar_scene(
        img_vis,
        up_final,
        K_vis,
        status_label=status,
        subtitle=sub,
        accent_bgr=accent,
        show_cube=show_obj,
        show_grid=show_obj,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), rendered)
    print(f"[DONE] Saved AR overlay to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
