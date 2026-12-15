#!/usr/bin/env python3
"""Measure uncontended single-process per-image wall-clock latency for Classical V0..V3 and GeoCalib."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TORCH_HOME", str(ROOT / ".cache" / "torch"))

from src.baselines.geocalib_wrapper import GeoCalibRunner
from src.classical.line_detector import detect_lines_canny_hough
from src.classical.ransac_vp import estimate_vp_and_horizon
from src.datasets.schema import scale_intrinsic_matrix
from src.datasets.york_urban import load_york_urban
from src.learning.features import extract_features


def main() -> int:
    with open(ROOT / "configs" / "default.yaml", "r") as f:
        cfg = yaml.safe_load(f)
    cfg_c = cfg["classical"]
    samples = load_york_urban(ROOT / cfg["paths"]["data_root"])[:50]

    # Check MPS availability upfront before running benchmark
    import torch
    if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        raise RuntimeError("MPS GPU unavailable inside sandbox; requires host Metal GPU access.")

    # Preload images to isolate pure algorithmic compute (not disk I/O)
    imgs = []
    for s in samples:
        im = cv2.imread(str(s.image_path))
        if im is not None:
            imgs.append((s, im))

    results = {"n_images": len(imgs)}
    for var in ["baseline", "length_msac", "manhattan_ortho", "irls_full"]:
        # Warmup 3
        for s, im in imgs[:3]:
            det = detect_lines_canny_hough(im, max_dim=int(cfg_c["max_image_dim"]))
            Kw = scale_intrinsic_matrix(s.K, det.scale_x, det.scale_y)
            estimate_vp_and_horizon(det, Kw, variant=var, compute_bootstrap=(var == "irls_full"))

        times = []
        for s, im in imgs:
            det = detect_lines_canny_hough(im, max_dim=int(cfg_c["max_image_dim"]))
            Kw = scale_intrinsic_matrix(s.K, det.scale_x, det.scale_y)
            est = estimate_vp_and_horizon(det, Kw, variant=var, compute_bootstrap=(var == "irls_full"))
            if var == "irls_full":
                _ = extract_features(det, est)
            times.append(est.total_time_ms)
        results[f"classical_{var}_ms"] = float(np.mean(times))
        results[f"classical_{var}_median_ms"] = float(np.median(times))
        print(f"Classical {var:16s}: mean={np.mean(times):5.2f} ms, median={np.median(times):5.2f} ms", flush=True)

    # Also measure V3 without bootstrap (core inference) vs with bootstrap (for gate)
    times_noboot = []
    for s, im in imgs:
        det = detect_lines_canny_hough(im, max_dim=int(cfg_c["max_image_dim"]))
        Kw = scale_intrinsic_matrix(s.K, det.scale_x, det.scale_y)
        est = estimate_vp_and_horizon(det, Kw, variant="irls_full", compute_bootstrap=False)
        times_noboot.append(est.total_time_ms)
    results["classical_irls_noboot_ms"] = float(np.mean(times_noboot))
    print(f"Classical irls_no_boot   : mean={np.mean(times_noboot):5.2f} ms", flush=True)

    # Measure GeoCalib on CPU (10 images) and MPS if available (30 images)
    import torch
    cpu_runner = GeoCalibRunner(weights="pinhole", device="cpu")
    for _, im in imgs[:2]:
        cpu_runner.predict_bgr(im, max_dim=int(cfg_c["max_image_dim"]))
    cpu_ts = [cpu_runner.predict_bgr(im, max_dim=int(cfg_c["max_image_dim"])).latency_ms for _, im in imgs[:12]]
    results["geocalib_cpu_ms"] = float(np.mean(cpu_ts))
    results["geocalib_cpu_median_ms"] = float(np.median(cpu_ts))
    print(f"GeoCalib CPU             : mean={np.mean(cpu_ts):6.1f} ms, median={np.median(cpu_ts):6.1f} ms", flush=True)
    del cpu_runner

    if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        raise RuntimeError("MPS GPU unavailable inside sandbox; requires host Metal GPU access.")
    mps_runner = GeoCalibRunner(weights="pinhole", device="mps")
    for _, im in imgs[:3]:
        mps_runner.predict_bgr(im, max_dim=int(cfg_c["max_image_dim"]))
    mps_ts = [mps_runner.predict_bgr(im, max_dim=int(cfg_c["max_image_dim"])).latency_ms for _, im in imgs[:30]]
    results["geocalib_mps_ms"] = float(np.mean(mps_ts))
    results["geocalib_mps_median_ms"] = float(np.median(mps_ts))
    print(f"GeoCalib Apple M2 MPS    : mean={np.mean(mps_ts):6.1f} ms, median={np.median(mps_ts):6.1f} ms", flush=True)
    del mps_runner

    out_path = ROOT / cfg["paths"]["results_root"] / "latency_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[DONE] Saved uncontended latency benchmark to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
