#!/usr/bin/env python3
"""
Person B: Pretrained GeoCalib (ECCV 2024) Benchmark & Latency Measurement.

Runs ETH Zurich's official GeoCalib pinhole model on YorkUrbanDB, LaMAR2k, and MegaDepth2k,
recording exact horizon error, gravity/roll/pitch error, predicted vFoV, internal GeoCalib
uncertainty, and wall-clock latency (ms) on the active device (MPS/CUDA/CPU) plus a CPU
timing calibration slice for apples-to-apples CPU latency comparison with the classical pipeline.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List

import cv2
import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TORCH_HOME", str(ROOT / ".cache" / "torch"))

from src.baselines.geocalib_wrapper import GeoCalibRunner
from src.classical.geometry import (
    compute_auc,
    gravity_angular_error_deg,
    horizon_error_hlw,
    roll_pitch_errors_deg,
)
from src.datasets.eth_calib import load_eth_calib_dataset
from src.datasets.schema import CalibSample, scale_intrinsic_matrix
from src.datasets.york_urban import load_york_urban


def run_dataset(
    runner: GeoCalibRunner,
    samples: List[CalibSample],
    ds_name: str,
    max_dim: int = 640,
) -> pd.DataFrame:
    rows = []
    # Warmup 3 images so MPS/JIT caches don't skew latency measurements
    for s in samples[: min(3, len(samples))]:
        try:
            runner.predict_image_path(s.image_path, max_dim=max_dim)
        except Exception:
            pass

    for s in tqdm(samples, desc=f"GeoCalib [{ds_name}] ({runner.device})"):
        img = cv2.imread(str(s.image_path))
        if img is None:
            continue
        h_orig, w_orig = img.shape[:2]
        K_gt = s.K.copy()
        if w_orig != s.width or h_orig != s.height:
            K_gt = scale_intrinsic_matrix(K_gt, w_orig / max(s.width, 1), h_orig / max(s.height, 1))

        pred = runner.predict_bgr(img, max_dim=max_dim)

        # Evaluate BOTH with predicted K (pure GeoCalib) AND with known GT K (AR camera API mode)
        hor_err_known_k = horizon_error_hlw(pred.up_pred, s.up_gt, K_gt, w_orig, h_orig)
        hor_err_pred_k = horizon_error_hlw(
            pred.up_pred, s.up_gt, K_gt, w_orig, h_orig, K_pred=pred.K_pred
        )
        grav_err = gravity_angular_error_deg(pred.up_pred, s.up_gt, sign_invariant=True)
        roll_err, pitch_err = roll_pitch_errors_deg(pred.up_pred, s.up_gt)

        vfov_gt_deg = float(np.degrees(2.0 * np.arctan((h_orig / 2.0) / K_gt[1, 1])))
        vfov_err_deg = abs(pred.vfov_pred_deg - vfov_gt_deg)

        rows.append(
            {
                "dataset": ds_name,
                "image_id": s.image_id,
                "device": runner.device,
                "geocalib_up_x": float(pred.up_pred[0]),
                "geocalib_up_y": float(pred.up_pred[1]),
                "geocalib_up_z": float(pred.up_pred[2]),
                "geocalib_roll_deg": pred.roll_pred_deg,
                "geocalib_pitch_deg": pred.pitch_pred_deg,
                "geocalib_vfov_deg": pred.vfov_pred_deg,
                "geocalib_vfov_err_deg": vfov_err_deg,
                "geocalib_horizon_err": hor_err_known_k,
                "geocalib_horizon_err_predK": hor_err_pred_k,
                "geocalib_gravity_err_deg": grav_err,
                "geocalib_roll_err_deg": roll_err,
                "geocalib_pitch_err_deg": pitch_err,
                "geocalib_grav_unc": pred.gravity_uncertainty,
                "geocalib_focal_unc": pred.focal_uncertainty,
                "geocalib_latency_ms": pred.latency_ms,
            }
        )
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run pretrained GeoCalib benchmark.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["york_urban", "lamar2k", "megadepth2k"],
        choices=["york_urban", "lamar2k", "megadepth2k"],
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--max-images", type=int, default=0, help="0 = run ALL images in dataset")
    parser.add_argument("--cpu-timing-n", type=int, default=30, help="Measure exact CPU latency on N images for apples-to-apples comparison.")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    data_root = ROOT / cfg["paths"]["data_root"]
    results_root = ROOT / cfg["paths"]["results_root"]
    results_root.mkdir(parents=True, exist_ok=True)
    max_dim = int(cfg["classical"]["max_image_dim"])

    runner = GeoCalibRunner(weights=cfg["geocalib"]["weights"], device=args.device)
    print(f"Loaded GeoCalib ({runner.weights}) on device={runner.device}", flush=True)

    # Also measure pure CPU inference latency on a small slice for fair CPU-vs-CPU comparison
    cpu_latency_ms = None
    if runner.device != "cpu" and args.cpu_timing_n > 0:
        print(f"Measuring pure CPU GeoCalib latency on {args.cpu_timing_n} images...", flush=True)
        cpu_runner = GeoCalibRunner(weights=cfg["geocalib"]["weights"], device="cpu")
        yud = load_york_urban(data_root)
        # warmup 2
        for s in yud[:2]:
            cpu_runner.predict_image_path(s.image_path, max_dim=max_dim)
        cpu_times = [
            cpu_runner.predict_image_path(s.image_path, max_dim=max_dim).latency_ms
            for s in yud[: min(args.cpu_timing_n, len(yud))]
        ]
        cpu_latency_ms = float(np.mean(cpu_times))
        print(f"  GeoCalib pure CPU latency: mean={cpu_latency_ms:.1f} ms/img (median={np.median(cpu_times):.1f} ms)", flush=True)
        del cpu_runner

    summaries = []
    for ds_name in args.datasets:
        if ds_name == "york_urban":
            samples = load_york_urban(data_root)
        else:
            all_samples = load_eth_calib_dataset(data_root, ds_name, max_samples=None, seed=int(cfg["seed"]))
            if args.max_images > 0 and len(all_samples) > args.max_images:
                # Prioritize the exact held-out cal+test split (50% = 1000 images) matching train_and_evaluate_gate.py!
                c_csv = results_root / f"classical_features_{ds_name}.csv"
                if c_csv.exists():
                    from sklearn.model_selection import train_test_split
                    df_c = pd.read_csv(c_csv)
                    tau = float(cfg["failure_prediction"]["primary_horizon_thresh"])
                    y_c = (df_c["horizon_err"].to_numpy() > tau).astype(int)
                    idx = np.arange(len(df_c))
                    _, idx_rest = train_test_split(idx, test_size=0.50, random_state=int(cfg["seed"]), stratify=y_c)
                    keep_ids = set(df_c.iloc[idx_rest]["image_id"].astype(str).tolist())
                    samples = [s for s in all_samples if str(s.image_id) in keep_ids][: args.max_images]
                else:
                    samples = load_eth_calib_dataset(data_root, ds_name, max_samples=args.max_images, seed=int(cfg["seed"]))
            else:
                samples = all_samples
        df = run_dataset(runner, samples, ds_name, max_dim=max_dim)
        if cpu_latency_ms is not None:
            df["geocalib_cpu_latency_ms"] = cpu_latency_ms
        else:
            df["geocalib_cpu_latency_ms"] = df["geocalib_latency_ms"]
        out_csv = results_root / f"geocalib_{ds_name}.csv"
        df.to_csv(out_csv, index=False)

        hor = df["geocalib_horizon_err"].to_numpy()
        hor_pk = df["geocalib_horizon_err_predK"].to_numpy()
        grav = df["geocalib_gravity_err_deg"].to_numpy()
        lat = df["geocalib_latency_ms"].to_numpy()
        s_dict = {
            "dataset": ds_name,
            "device": runner.device,
            "n_images": int(len(df)),
            "horizon_mean": float(np.mean(hor)),
            "horizon_median": float(np.median(hor)),
            "horizon_auc_025_pct": float(100.0 * compute_auc(hor, 0.25)),
            "horizon_predK_mean": float(np.mean(hor_pk)),
            "horizon_predK_auc_025_pct": float(100.0 * compute_auc(hor_pk, 0.25)),
            "fail_rate_hor005_pct": float(100.0 * np.mean(hor > 0.05)),
            "gravity_mean_deg": float(np.mean(grav)),
            "gravity_median_deg": float(np.median(grav)),
            "gravity_auc_5_pct": float(100.0 * compute_auc(grav, 5.0)),
            "roll_median_deg": float(np.median(df["geocalib_roll_err_deg"].to_numpy())),
            "pitch_median_deg": float(np.median(df["geocalib_pitch_err_deg"].to_numpy())),
            "latency_device_mean_ms": float(np.mean(lat)),
            "latency_cpu_mean_ms": float(cpu_latency_ms if cpu_latency_ms is not None else np.mean(lat)),
        }
        summaries.append(s_dict)
        print(
            f"  GeoCalib {ds_name:12s} (n={s_dict['n_images']:4d}) | Hor med={s_dict['horizon_median']:.4f} mean={s_dict['horizon_mean']:.4f} "
            f"AUC@0.25={s_dict['horizon_auc_025_pct']:5.1f}% | Grav med={s_dict['gravity_median_deg']:4.2f} deg mean={s_dict['gravity_mean_deg']:4.2f} deg | "
            f"{runner.device}={s_dict['latency_device_mean_ms']:.1f} ms | CPU={s_dict['latency_cpu_mean_ms']:.1f} ms",
            flush=True,
        )

    sum_path = results_root / "geocalib_summary.csv"
    df_sum = pd.DataFrame(summaries)
    if sum_path.exists():
        old = pd.read_csv(sum_path)
        old = old[~old["dataset"].isin(args.datasets)]
        df_sum = pd.concat([old, df_sum], ignore_index=True)
    df_sum.to_csv(sum_path, index=False)
    with open(results_root / "geocalib_summary.json", "w") as f:
        json.dump(df_sum.to_dict(orient="records"), f, indent=2)

    print(f"\n[DONE] Saved GeoCalib benchmark results to {results_root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
