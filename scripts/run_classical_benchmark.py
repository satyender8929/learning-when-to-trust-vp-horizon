#!/usr/bin/env python3
"""
Person A: Classical Vanishing-Point & Horizon Benchmark + Feature Extraction.

Runs:
  1. Full 4-stage RANSAC ablation (V0 baseline -> V1 length_msac -> V2 manhattan_ortho -> V3 irls_full)
     across YorkUrbanDB, LaMAR2k, and MegaDepth2k.
  2. Uncalibrated focal-prior comparison (f = max(W, H), no known K) for fair single-image
     comparison with GeoCalib.
  3. Extracts all 45 geometric, consensus, stability, and structural features for Person B's
     calibrated failure predictor.

Outputs saved under `results/`:
  - classical_ablations_summary.csv / .json
  - classical_features_<dataset>.csv         (calibrated AR known-K mode)
  - classical_features_<dataset>_uncal.csv   (uncalibrated single-image prior mode)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.classical.geometry import (
    compute_auc,
    gravity_angular_error_deg,
    horizon_error_hlw,
    roll_pitch_errors_deg,
    vp_angular_errors_deg,
)
from src.classical.line_detector import detect_lines_canny_hough
from src.classical.ransac_vp import estimate_vp_and_horizon
from src.datasets.eth_calib import load_eth_calib_dataset
from src.datasets.schema import CalibSample, default_intrinsic_matrix, scale_intrinsic_matrix
from src.datasets.york_urban import load_york_urban
from src.learning.features import extract_features


VARIANTS = ["baseline", "length_msac", "manhattan_ortho", "irls_full"]


def _process_one_ablation(args_tuple: Tuple[CalibSample, dict, bool]) -> Dict[str, dict]:
    """Worker: run all 4 ablation variants + uncalibrated V3 on a single sample."""
    sample, cfg_c, run_all_variants = args_tuple
    img = cv2.imread(str(sample.image_path))
    if img is None:
        return {}

    h_orig, w_orig = img.shape[:2]
    det = detect_lines_canny_hough(
        img,
        max_dim=int(cfg_c["max_image_dim"]),
        canny_sigma=float(cfg_c["canny_sigma"]),
        hough_rho=float(cfg_c["hough_rho"]),
        hough_theta_deg=float(cfg_c["hough_theta_deg"]),
        hough_threshold=int(cfg_c["hough_threshold"]),
        min_line_length_frac=float(cfg_c["hough_min_line_length_frac"]),
        max_line_gap_frac=float(cfg_c["hough_max_line_gap_frac"]),
        max_segments=int(cfg_c["max_segments"]),
    )

    # Scale ground-truth K to match actual decoded image size if CSV dims differed slightly, then to working res
    K_gt_orig = sample.K.copy()
    if w_orig != sample.width or h_orig != sample.height:
        K_gt_orig = scale_intrinsic_matrix(K_gt_orig, w_orig / max(sample.width, 1), h_orig / max(sample.height, 1))
    K_work_gt = scale_intrinsic_matrix(K_gt_orig, det.scale_x, det.scale_y)
    K_work_uncal = default_intrinsic_matrix(det.work_width, det.work_height, focal_scale=1.0)

    # Deterministic per-image seed
    img_seed = abs(hash((sample.dataset, sample.image_id))) % (2**31 - 1)
    out: Dict[str, dict] = {}

    variants_to_run = VARIANTS if run_all_variants else ["irls_full"]
    for var in variants_to_run:
        est = estimate_vp_and_horizon(
            det,
            K_work_gt,
            variant=var,  # type: ignore[arg-type]
            ransac_iters=int(cfg_c["ransac_iterations"]),
            angle_thresh_deg=float(cfg_c["ransac_angle_thresh_deg"]),
            bootstrap_restarts=int(cfg_c["bootstrap_restarts"]),
            irls_iters=int(cfg_c["irls_iters"]),
            irls_huber_deg=float(cfg_c["irls_huber_deg"]),
            seed=img_seed,
            compute_bootstrap=(var == "irls_full"),
        )
        hor_err = horizon_error_hlw(est.up_pred, sample.up_gt, K_work_gt, det.work_width, det.work_height)
        grav_err = gravity_angular_error_deg(est.up_pred, sample.up_gt, sign_invariant=True)
        roll_err, pitch_err = roll_pitch_errors_deg(est.up_pred, sample.up_gt)

        row: dict = {
            "dataset": sample.dataset,
            "image_id": sample.image_id,
            "image_path": str(sample.image_path.relative_to(ROOT)) if sample.image_path.is_relative_to(ROOT) else str(sample.image_path),
            "scene_type": sample.scene_type,
            "variant": var,
            "width": w_orig,
            "height": h_orig,
            "roll_gt_deg": sample.roll_gt_deg,
            "pitch_gt_deg": sample.pitch_gt_deg,
            "roll_pred_deg": est.roll_pred_deg,
            "pitch_pred_deg": est.pitch_pred_deg,
            "up_gt_x": float(sample.up_gt[0]),
            "up_gt_y": float(sample.up_gt[1]),
            "up_gt_z": float(sample.up_gt[2]),
            "up_pred_x": float(est.up_pred[0]),
            "up_pred_y": float(est.up_pred[1]),
            "up_pred_z": float(est.up_pred[2]),
            "horizon_err": hor_err,
            "gravity_err_deg": grav_err,
            "roll_err_deg": roll_err,
            "pitch_err_deg": pitch_err,
            "detect_time_ms": det.detect_time_ms,
            "ransac_time_ms": est.ransac_time_ms,
            "total_time_ms": est.total_time_ms,
            "is_degenerate": int(est.is_degenerate),
        }

        if sample.vps_gt is not None:
            per_vp, mean_vp = vp_angular_errors_deg(est.vps_pred, sample.vps_gt)
            row["vp_err_0_deg"] = float(per_vp[0])
            row["vp_err_1_deg"] = float(per_vp[1])
            row["vp_err_2_deg"] = float(per_vp[2])
            row["vp_err_mean_deg"] = float(mean_vp)

        if var == "irls_full":
            feats = extract_features(det, est)
            row.update(feats)
        else:
            row["n_segments"] = float(len(det.segments))

        out[var] = row

    # Also evaluate uncalibrated prior K (pure single-image mode without known intrinsics)
    est_u = estimate_vp_and_horizon(
        det,
        K_work_uncal,
        variant="irls_full",
        ransac_iters=int(cfg_c["ransac_iterations"]),
        angle_thresh_deg=float(cfg_c["ransac_angle_thresh_deg"]),
        bootstrap_restarts=int(cfg_c["bootstrap_restarts"]),
        irls_iters=int(cfg_c["irls_iters"]),
        irls_huber_deg=float(cfg_c["irls_huber_deg"]),
        seed=img_seed,
        compute_bootstrap=True,
    )
    hor_err_u = horizon_error_hlw(
        est_u.up_pred, sample.up_gt, K_work_gt, det.work_width, det.work_height, K_pred=K_work_uncal
    )
    grav_err_u = gravity_angular_error_deg(est_u.up_pred, sample.up_gt, sign_invariant=True)
    roll_err_u, pitch_err_u = roll_pitch_errors_deg(est_u.up_pred, sample.up_gt)
    row_u: dict = {
        "dataset": sample.dataset,
        "image_id": sample.image_id,
        "image_path": str(sample.image_path),
        "scene_type": sample.scene_type,
        "variant": "irls_uncalibrated",
        "width": w_orig,
        "height": h_orig,
        "roll_gt_deg": sample.roll_gt_deg,
        "pitch_gt_deg": sample.pitch_gt_deg,
        "roll_pred_deg": est_u.roll_pred_deg,
        "pitch_pred_deg": est_u.pitch_pred_deg,
        "up_gt_x": float(sample.up_gt[0]),
        "up_gt_y": float(sample.up_gt[1]),
        "up_gt_z": float(sample.up_gt[2]),
        "up_pred_x": float(est_u.up_pred[0]),
        "up_pred_y": float(est_u.up_pred[1]),
        "up_pred_z": float(est_u.up_pred[2]),
        "horizon_err": hor_err_u,
        "gravity_err_deg": grav_err_u,
        "roll_err_deg": roll_err_u,
        "pitch_err_deg": pitch_err_u,
        "detect_time_ms": det.detect_time_ms,
        "ransac_time_ms": est_u.ransac_time_ms,
        "total_time_ms": est_u.total_time_ms,
        "is_degenerate": int(est_u.is_degenerate),
    }
    row_u.update(extract_features(det, est_u))
    out["irls_uncalibrated"] = row_u
    return out


def summarize_df(df: pd.DataFrame, dataset: str, variant: str) -> dict:
    hor = df["horizon_err"].to_numpy(dtype=np.float64)
    grav = df["gravity_err_deg"].to_numpy(dtype=np.float64)
    roll = df["roll_err_deg"].to_numpy(dtype=np.float64)
    pitch = df["pitch_err_deg"].to_numpy(dtype=np.float64)
    lat = df["total_time_ms"].to_numpy(dtype=np.float64)

    summary = {
        "dataset": dataset,
        "variant": variant,
        "n_images": int(len(df)),
        "horizon_mean": float(np.mean(hor)),
        "horizon_median": float(np.median(hor)),
        "horizon_p90": float(np.percentile(hor, 90)),
        "horizon_auc_025_pct": float(100.0 * compute_auc(hor, 0.25)),
        "fail_rate_hor005_pct": float(100.0 * np.mean(hor > 0.05)),
        "fail_rate_hor010_pct": float(100.0 * np.mean(hor > 0.10)),
        "gravity_mean_deg": float(np.mean(grav)),
        "gravity_median_deg": float(np.median(grav)),
        "gravity_auc_5_pct": float(100.0 * compute_auc(grav, 5.0)),
        "gravity_auc_10_pct": float(100.0 * compute_auc(grav, 10.0)),
        "fail_rate_grav5_pct": float(100.0 * np.mean(grav > 5.0)),
        "roll_median_deg": float(np.median(roll)),
        "pitch_median_deg": float(np.median(pitch)),
        "latency_mean_ms": float(np.mean(lat)),
        "latency_median_ms": float(np.median(lat)),
    }
    if "vp_err_0_deg" in df.columns and df["vp_err_0_deg"].notna().all():
        vp_all = np.concatenate(
            [df["vp_err_0_deg"].to_numpy(), df["vp_err_1_deg"].to_numpy(), df["vp_err_2_deg"].to_numpy()]
        )
        summary["vp_median_deg"] = float(np.median(vp_all))
        summary["vp_mean_deg"] = float(np.mean(vp_all))
        summary["vp_aa3_pct"] = float(100.0 * compute_auc(vp_all, 3.0))
        summary["vp_aa5_pct"] = float(100.0 * compute_auc(vp_all, 5.0))
        summary["vp_aa10_pct"] = float(100.0 * compute_auc(vp_all, 10.0))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Person A classical VP/horizon ablations & feature extraction.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["york_urban", "lamar2k", "megadepth2k"],
        choices=["york_urban", "lamar2k", "megadepth2k"],
    )
    parser.add_argument("--workers", type=int, default=max(1, min(6, (os.cpu_count() or 4) - 1)))
    parser.add_argument("--ablation-subset", type=int, default=500, help="Images per large dataset for V0-V2 ablations (V3 always runs on ALL).")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    data_root = ROOT / cfg["paths"]["data_root"]
    results_root = ROOT / cfg["paths"]["results_root"]
    results_root.mkdir(parents=True, exist_ok=True)
    cfg_c = cfg["classical"]

    all_summaries: List[dict] = []

    for ds_name in args.datasets:
        print(f"\n=== Classical Benchmark: {ds_name} ===", flush=True)
        if ds_name == "york_urban":
            samples = load_york_urban(data_root)
        else:
            samples = load_eth_calib_dataset(data_root, ds_name)
        print(f"Loaded {len(samples)} images for {ds_name}", flush=True)

        # Run all 4 ablation variants on ALL YorkUrbanDB images and on `ablation_subset` of large datasets
        # (and full V3 + uncalibrated V3 on 100% of every dataset!)
        rng = np.random.default_rng(int(cfg["seed"]))
        if len(samples) <= args.ablation_subset:
            ablation_idxs = set(range(len(samples)))
        else:
            ablation_idxs = set(rng.choice(len(samples), size=args.ablation_subset, replace=False).tolist())

        tasks = [(s, cfg_c, (i in ablation_idxs)) for i, s in enumerate(samples)]
        per_variant_rows: Dict[str, List[dict]] = {v: [] for v in VARIANTS + ["irls_uncalibrated"]}

        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for res in tqdm(pool.map(_process_one_ablation, tasks, chunksize=8), total=len(tasks), desc=ds_name):
                for k, row in res.items():
                    per_variant_rows[k].append(row)

        # Save full feature tables for V3 (calibrated and uncalibrated)
        df_full = pd.DataFrame(per_variant_rows["irls_full"])
        df_full.to_csv(results_root / f"classical_features_{ds_name}.csv", index=False)

        df_uncal = pd.DataFrame(per_variant_rows["irls_uncalibrated"])
        df_uncal.to_csv(results_root / f"classical_features_{ds_name}_uncal.csv", index=False)

        # Save matched ablation subset table for clean paired comparison across V0..V3
        ablation_ids = set(pd.DataFrame(per_variant_rows["baseline"])["image_id"].tolist())
        ablation_rows_combined = []
        for var in VARIANTS:
            df_v = pd.DataFrame(per_variant_rows[var])
            df_v_matched = df_v[df_v["image_id"].isin(ablation_ids)].copy()
            ablation_rows_combined.append(df_v_matched)
            s_match = summarize_df(df_v_matched, ds_name, var)
            all_summaries.append(s_match)
            vp_str = (
                f" | VP med={s_match['vp_median_deg']:.2f} deg AA@3={s_match['vp_aa3_pct']:.1f}% AA@5={s_match['vp_aa5_pct']:.1f}% AA@10={s_match['vp_aa10_pct']:.1f}%"
                if "vp_median_deg" in s_match
                else ""
            )
            print(
                f"  {var:16s} (n={s_match['n_images']:4d}) | Hor med={s_match['horizon_median']:.4f} mean={s_match['horizon_mean']:.4f} "
                f"AUC@0.25={s_match['horizon_auc_025_pct']:5.1f}% Fail(>0.05)={s_match['fail_rate_hor005_pct']:5.1f}% | "
                f"Grav med={s_match['gravity_median_deg']:4.2f} deg mean={s_match['gravity_mean_deg']:5.2f} deg{vp_str} | {s_match['latency_mean_ms']:5.1f} ms",
                flush=True,
            )

        # Also summarize full dataset V3 calibrated & uncalibrated
        s_full = summarize_df(df_full, ds_name, "irls_full_all")
        s_uncal = summarize_df(df_uncal, ds_name, "irls_uncalibrated_all")
        all_summaries.extend([s_full, s_uncal])
        print(
            f"  {'irls_full_all':16s} (n={s_full['n_images']:4d}) | Hor med={s_full['horizon_median']:.4f} mean={s_full['horizon_mean']:.4f} "
            f"AUC@0.25={s_full['horizon_auc_025_pct']:5.1f}% Fail(>0.05)={s_full['fail_rate_hor005_pct']:5.1f}% | "
            f"Grav med={s_full['gravity_median_deg']:4.2f} deg mean={s_full['gravity_mean_deg']:5.2f} deg | {s_full['latency_mean_ms']:5.1f} ms",
            flush=True,
        )
        print(
            f"  {'irls_uncal_all':16s} (n={s_uncal['n_images']:4d}) | Hor med={s_uncal['horizon_median']:.4f} mean={s_uncal['horizon_mean']:.4f} "
            f"AUC@0.25={s_uncal['horizon_auc_025_pct']:5.1f}% Fail(>0.05)={s_uncal['fail_rate_hor005_pct']:5.1f}% | "
            f"Grav med={s_uncal['gravity_median_deg']:4.2f} deg mean={s_uncal['gravity_mean_deg']:5.2f} deg | {s_uncal['latency_mean_ms']:5.1f} ms",
            flush=True,
        )

        pd.concat(ablation_rows_combined, ignore_index=True).to_csv(
            results_root / f"classical_ablation_matched_{ds_name}.csv", index=False
        )

    # Merge or write summary CSV/JSON
    sum_path = results_root / "classical_ablations_summary.csv"
    df_sum = pd.DataFrame(all_summaries)
    if sum_path.exists():
        old = pd.read_csv(sum_path)
        old = old[~old["dataset"].isin(args.datasets)]
        df_sum = pd.concat([old, df_sum], ignore_index=True)
    df_sum.to_csv(sum_path, index=False)
    with open(results_root / "classical_ablations_summary.json", "w") as f:
        json.dump(df_sum.to_dict(orient="records"), f, indent=2)

    print(f"\n[DONE] Saved classical benchmark outputs to {results_root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
