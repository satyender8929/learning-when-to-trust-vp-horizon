#!/usr/bin/env python3
"""
Person B: Calibrated Failure Prediction, Conformal Risk Control, Cross-Dataset Transfer,
Feature-Group Ablations, and Hybrid Classical-GeoCalib Gating Evaluation.

Reads:
  - results/classical_features_<dataset>.csv         (Person A calibrated AR mode)
  - results/classical_features_<dataset>_uncal.csv   (Person A uncalibrated mode)
  - results/geocalib_<dataset>.csv                   (Person B GeoCalib benchmark)

Writes:
  - results/gate_evaluation_full.json                (complete structured experimental results)
  - results/test_predictions_<dataset>.csv           (per-image test predictions for plotting & AR demo)
  - results/feature_importance_<dataset>.csv
  - results/model_comparison_<dataset>.csv
  - results/cross_dataset_summary.csv
  - results/conformal_risk_<dataset>.csv
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.learning.calibration import (
    PlattCalibrator,
    calibration_summary,
    compute_ece,
    conformal_selective_risk_control,
)
from src.learning.failure_predictor import (
    build_model_suite,
    compute_feature_importances,
    compute_heuristic_risk_scores,
    fit_calibrated_model,
)
from src.learning.features import ALL_FEATURE_NAMES, FEATURE_GROUPS, get_feature_columns
from src.learning.gating import (
    compute_hybrid_gating_curve,
    compute_risk_coverage,
    summarize_operating_point,
)


def load_merged_dataset(
    results_root: Path, dataset: str, uncalibrated: bool = False
) -> pd.DataFrame:
    """Merge classical features/errors with GeoCalib predictions on `image_id` (left join preserves full train split)."""
    suffix = "_uncal" if uncalibrated else ""
    c_path = results_root / f"classical_features_{dataset}{suffix}.csv"
    g_path = results_root / f"geocalib_{dataset}.csv"
    if not c_path.exists():
        raise FileNotFoundError(f"Missing classical features CSV: {c_path}")
    df_c = pd.read_csv(c_path)
    df_c["image_id"] = df_c["image_id"].astype(str)

    if g_path.exists() and g_path.stat().st_size > 20:
        df_g = pd.read_csv(g_path)
        if "image_id" in df_g.columns and len(df_g) > 0:
            df_g["image_id"] = df_g["image_id"].astype(str)
            df = df_c.merge(df_g, on=["dataset", "image_id"], how="left")
        else:
            df = df_c.copy()
    else:
        df = df_c.copy()
    return df


def split_train_cal_test(
    df: pd.DataFrame, y_fail: np.ndarray, seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic stratified 50% train / 25% calibration / 25% test split.

    If GeoCalib predictions are present on a fixed 50% benchmark split, align `train` vs `cal+test`
    with that fixed partition so 100% of `df_cal` and `df_te` carry paired GeoCalib predictions
    across all classical pipeline revisions.
    """
    idx = np.arange(len(df))
    if (
        "geocalib_horizon_err" in df.columns
        and 0.45 * len(df) <= df["geocalib_horizon_err"].notna().sum() < len(df)
    ):
        has_g = df["geocalib_horizon_err"].notna().to_numpy()
        idx_tr = idx[~has_g]
        idx_rest = idx[has_g]
    else:
        strat = y_fail if len(np.unique(y_fail)) > 1 and np.min(np.bincount(y_fail)) >= 4 else None
        idx_tr, idx_rest = train_test_split(idx, test_size=0.50, random_state=seed, stratify=strat)

    strat_rest = (
        y_fail[idx_rest]
        if len(np.unique(y_fail[idx_rest])) > 1 and np.min(np.bincount(y_fail[idx_rest])) >= 2
        else None
    )
    idx_ca, idx_te = train_test_split(idx_rest, test_size=0.50, random_state=seed + 1, stratify=strat_rest)
    return (
        df.iloc[idx_tr].reset_index(drop=True),
        df.iloc[idx_ca].reset_index(drop=True),
        df.iloc[idx_te].reset_index(drop=True),
        idx_tr,
        idx_ca,
        idx_te,
    )


def evaluate_in_domain(
    df: pd.DataFrame,
    dataset: str,
    fail_thresh_hor: float = 0.05,
    seed: int = 42,
    results_root: Path = ROOT / "results",
    save_prefix: str = "",
) -> dict:
    """Run full in-domain training, calibration, ablations, conformal risk, and hybrid gating."""
    y_all = (df["horizon_err"].to_numpy(dtype=np.float64) > fail_thresh_hor).astype(int)
    df_tr, df_ca, df_te, idx_tr, idx_ca, idx_te = split_train_cal_test(df, y_all, seed=seed)

    y_tr = (df_tr["horizon_err"].to_numpy() > fail_thresh_hor).astype(int)
    y_ca = (df_ca["horizon_err"].to_numpy() > fail_thresh_hor).astype(int)
    y_te = (df_te["horizon_err"].to_numpy() > fail_thresh_hor).astype(int)

    e_tr = df_tr["horizon_err"].to_numpy(dtype=np.float64)
    e_te = df_te["horizon_err"].to_numpy(dtype=np.float64)
    g_te = df_te["gravity_err_deg"].to_numpy(dtype=np.float64)
    has_geocalib = ("geocalib_horizon_err" in df_te.columns) and bool(df_te["geocalib_horizon_err"].notna().all())

    # Prefer uncontended single-thread latency benchmark if available for honest compute analysis
    lat_bench_path = results_root / "latency_benchmark.json"
    uncontended_classical_ms = None
    uncontended_geocalib_cpu_ms = None
    uncontended_geocalib_mps_ms = None
    if lat_bench_path.exists():
        with open(lat_bench_path, "r") as lf:
            lb = json.load(lf)
        uncontended_classical_ms = float(lb.get("classical_irls_full_ms", 0.0)) or None
        uncontended_geocalib_cpu_ms = float(lb.get("geocalib_cpu_ms", 0.0)) or None
        uncontended_geocalib_mps_ms = float(lb.get("geocalib_mps_ms", 0.0)) or None

    # 1. Fit full model suite + calibration methods
    suite = build_model_suite(seed=seed)
    fitted_models = {}
    model_rows = []
    rc_curves_dict = {}
    rc_grav_dict = {}
    reliability_data = {}

    # Measure gate inference latency cleanly
    for m_name, (est, is_reg) in suite.items():
        fm = fit_calibrated_model(
            m_name, est, is_reg, df_tr, y_tr, e_tr, df_ca, y_ca, ALL_FEATURE_NAMES
        )
        fitted_models[m_name] = fm

        t0 = time.perf_counter()
        p_raw = fm.predict_raw(df_te)
        p_platt = fm.predict_calibrated(df_te, "platt")
        gate_ms = (time.perf_counter() - t0) * 1000.0 / max(len(df_te), 1)
        p_temp = fm.predict_calibrated(df_te, "temperature")
        p_iso = fm.predict_calibrated(df_te, "isotonic")

        for cal_method, probs in [
            ("raw", p_raw),
            ("temperature", p_temp),
            ("platt", p_platt),
            ("isotonic", p_iso),
        ]:
            cs = calibration_summary(y_te, probs, n_bins=12)
            rc_h = compute_risk_coverage(f"{m_name}_{cal_method}", probs, e_te, y_te)
            rc_g = compute_risk_coverage(f"{m_name}_{cal_method}", probs, g_te, (g_te > 5.0).astype(int))
            row = {
                "dataset": dataset,
                "model": m_name,
                "calibration": cal_method,
                **cs,
                "aurc_hor": rc_h.aurc,
                "e_aurc_hor": rc_h.e_aurc,
                "oracle_aurc_hor": rc_h.oracle_aurc,
                "aurc_grav": rc_g.aurc,
                "e_aurc_grav": rc_g.e_aurc,
                "gate_latency_ms": gate_ms,
            }
            model_rows.append(row)

            if cal_method == "platt":
                rc_curves_dict[m_name] = {
                    "coverages": rc_h.coverages.tolist(),
                    "mean_risks": rc_h.mean_risks.tolist(),
                    "median_risks": rc_h.median_risks.tolist(),
                    "fail_rates": rc_h.fail_rates.tolist(),
                    "aurc": rc_h.aurc,
                    "e_aurc": rc_h.e_aurc,
                    "oracle_aurc": rc_h.oracle_aurc,
                }
                rc_grav_dict[m_name] = {
                    "coverages": rc_g.coverages.tolist(),
                    "mean_risks": rc_g.mean_risks.tolist(),
                    "median_risks": rc_g.median_risks.tolist(),
                    "aurc": rc_g.aurc,
                    "e_aurc": rc_g.e_aurc,
                }

        # Store reliability diagram bins for raw vs platt vs isotonic on primary models
        if m_name in ("hgb_classifier", "calibrated_ensemble", "random_forest", "logistic_l2", "mlp_meta"):
            _, _, rel_raw = compute_ece(y_te, p_raw, n_bins=10)
            _, _, rel_platt = compute_ece(y_te, p_platt, n_bins=10)
            _, _, rel_iso = compute_ece(y_te, p_iso, n_bins=10)
            reliability_data[m_name] = {
                "raw": {k: v.tolist() for k, v in rel_raw.items()},
                "platt": {k: v.tolist() for k, v in rel_platt.items()},
                "isotonic": {k: v.tolist() for k, v in rel_iso.items()},
            }

    # 2. Evaluate zero-training heuristic baselines on the exact same test set
    heur_scores = compute_heuristic_risk_scores(df_te)
    for h_name, h_score in heur_scores.items():
        # Convert heuristic score monotonically via calibration-set Platt scaling just to compute AUROC/ECE fairly
        h_cal_score = compute_heuristic_risk_scores(df_ca)[h_name]
        # Rank-normalize to (0.01, 0.99)
        lo, hi = np.percentile(h_cal_score, 2), np.percentile(h_cal_score, 98)
        span = max(hi - lo, 1e-6)
        p_ca_h = np.clip((h_cal_score - lo) / span, 1e-4, 1.0 - 1e-4)
        p_te_h = np.clip((h_score - lo) / span, 1e-4, 1.0 - 1e-4)
        platt_h = PlattCalibrator().fit(p_ca_h, y_ca)
        p_te_h_cal = platt_h.predict(p_te_h)

        cs = calibration_summary(y_te, p_te_h_cal, n_bins=12)
        rc_h = compute_risk_coverage(h_name, h_score, e_te, y_te)
        rc_g = compute_risk_coverage(h_name, h_score, g_te, (g_te > 5.0).astype(int))
        model_rows.append(
            {
                "dataset": dataset,
                "model": h_name,
                "calibration": "platt",
                **cs,
                "aurc_hor": rc_h.aurc,
                "e_aurc_hor": rc_h.e_aurc,
                "oracle_aurc_hor": rc_h.oracle_aurc,
                "aurc_grav": rc_g.aurc,
                "e_aurc_grav": rc_g.e_aurc,
                "gate_latency_ms": 0.01,
            }
        )
        rc_curves_dict[h_name] = {
            "coverages": rc_h.coverages.tolist(),
            "mean_risks": rc_h.mean_risks.tolist(),
            "median_risks": rc_h.median_risks.tolist(),
            "fail_rates": rc_h.fail_rates.tolist(),
            "aurc": rc_h.aurc,
            "e_aurc": rc_h.e_aurc,
            "oracle_aurc": rc_h.oracle_aurc,
        }
        rc_grav_dict[h_name] = {
            "coverages": rc_g.coverages.tolist(),
            "mean_risks": rc_g.mean_risks.tolist(),
            "median_risks": rc_g.median_risks.tolist(),
            "aurc": rc_g.aurc,
            "e_aurc": rc_g.e_aurc,
        }

    # Oracle & random risk-coverage reference curves
    rc_oracle = compute_risk_coverage("oracle", e_te, e_te, y_te)
    rc_curves_dict["oracle"] = {
        "coverages": rc_oracle.coverages.tolist(),
        "mean_risks": rc_oracle.mean_risks.tolist(),
        "median_risks": rc_oracle.median_risks.tolist(),
        "fail_rates": rc_oracle.fail_rates.tolist(),
        "aurc": rc_oracle.aurc,
        "e_aurc": 0.0,
        "oracle_aurc": rc_oracle.oracle_aurc,
    }
    rc_grav_oracle = compute_risk_coverage("oracle", g_te, g_te, (g_te > 5.0).astype(int))
    rc_grav_dict["oracle"] = {
        "coverages": rc_grav_oracle.coverages.tolist(),
        "mean_risks": rc_grav_oracle.mean_risks.tolist(),
        "median_risks": rc_grav_oracle.median_risks.tolist(),
        "aurc": rc_grav_oracle.aurc,
        "e_aurc": 0.0,
    }

    # Select primary calibrated failure predictor strictly via 5-fold CV on df_train
    # (keeps df_cal 100% untouched for valid post-hoc calibration & conformal risk guarantees!)
    from sklearn.model_selection import StratifiedKFold, cross_val_score

    best_model_name = "hgb_classifier"
    best_cv_auroc = -1.0
    X_tr_cv = df_tr[ALL_FEATURE_NAMES].to_numpy(dtype=np.float64)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for m_name in ("logistic_l2", "random_forest", "hgb_classifier", "calibrated_ensemble"):
        est_cv, _ = build_model_suite(seed=seed)[m_name]
        scores_cv = cross_val_score(est_cv, X_tr_cv, y_tr, cv=cv, scoring="roc_auc", n_jobs=-1)
        mean_cv = float(np.mean(scores_cv))
        if mean_cv > best_cv_auroc:
            best_cv_auroc = mean_cv
            best_model_name = m_name
    primary_fm = fitted_models[best_model_name]
    p_ca_primary = primary_fm.predict_calibrated(df_ca, "platt")
    p_te_primary = primary_fm.predict_calibrated(df_te, "platt")

    # 3. Conformal Selective Risk Control (finite-sample distribution-free guarantees!)
    conformal_res = conformal_selective_risk_control(
        p_ca_primary, y_ca, p_te_primary, y_te, e_te, alphas=[0.05, 0.10, 0.15, 0.20], delta=0.05
    )
    conformal_dicts = [asdict(r) for r in conformal_res]

    # 4. Feature-Group Progressive & Leave-One-Group-Out Ablations (using primary architecture)
    group_order = list(FEATURE_GROUPS.keys())
    feat_ablation_rows = []
    # Progressive addition
    acc_groups: List[str] = []
    for g_name in group_order:
        acc_groups.append(g_name)
        cols = get_feature_columns(acc_groups)
        est_g, is_reg_g = build_model_suite(seed=seed)[best_model_name]
        fm_g = fit_calibrated_model(
            f"prog_{g_name}", est_g, is_reg_g, df_tr, y_tr, e_tr, df_ca, y_ca, cols
        )
        p_g = fm_g.predict_calibrated(df_te, "platt")
        cs_g = calibration_summary(y_te, p_g, n_bins=12)
        rc_g = compute_risk_coverage(f"prog_{g_name}", p_g, e_te, y_te)
        feat_ablation_rows.append(
            {
                "mode": "progressive",
                "group": "+".join(acc_groups),
                "added_group": g_name,
                "n_features": len(cols),
                **cs_g,
                "aurc_hor": rc_g.aurc,
                "e_aurc_hor": rc_g.e_aurc,
            }
        )
    # Single group alone
    for g_name in group_order:
        cols = get_feature_columns([g_name])
        est_g, is_reg_g = build_model_suite(seed=seed)[best_model_name]
        fm_g = fit_calibrated_model(
            f"only_{g_name}", est_g, is_reg_g, df_tr, y_tr, e_tr, df_ca, y_ca, cols
        )
        p_g = fm_g.predict_calibrated(df_te, "platt")
        cs_g = calibration_summary(y_te, p_g, n_bins=12)
        rc_g = compute_risk_coverage(f"only_{g_name}", p_g, e_te, y_te)
        feat_ablation_rows.append(
            {
                "mode": "single_group",
                "group": g_name,
                "added_group": g_name,
                "n_features": len(cols),
                **cs_g,
                "aurc_hor": rc_g.aurc,
                "e_aurc_hor": rc_g.e_aurc,
            }
        )

    # Permutation feature importance on held-out test set
    imp_df = compute_feature_importances(primary_fm, df_te, y_te, n_repeats=10, seed=seed)

    # 5. Hybrid Classical + GeoCalib Gating Pareto Curves (both MPS/device & CPU latency!)
    hybrid_summary = {}
    if has_geocalib:
        deep_hor = df_te["geocalib_horizon_err"].to_numpy(dtype=np.float64)
        deep_grav = df_te["geocalib_gravity_err_deg"].to_numpy(dtype=np.float64)
        c_ms = (
            np.full(len(df_te), uncontended_classical_ms, dtype=np.float64)
            if uncontended_classical_ms is not None
            else df_te["total_time_ms"].to_numpy(dtype=np.float64)
        )
        d_ms_dev = (
            np.full(len(df_te), uncontended_geocalib_mps_ms, dtype=np.float64)
            if uncontended_geocalib_mps_ms is not None
            else df_te["geocalib_latency_ms"].to_numpy(dtype=np.float64)
        )
        d_ms_cpu = (
            np.full(len(df_te), uncontended_geocalib_cpu_ms, dtype=np.float64)
            if uncontended_geocalib_cpu_ms is not None
            else df_te["geocalib_cpu_latency_ms"].to_numpy(dtype=np.float64)
        )

        for lat_label, d_ms in [("device", d_ms_dev), ("cpu", d_ms_cpu)]:
            curves_hor = {}
            curves_grav = {}
            ops_hor = {}
            ops_grav = {}
            gate_candidates = {
                "ours_calibrated": p_te_primary,
                "heur_line_count": heur_scores["heur_line_count"],
                "heur_inlier_count": heur_scores["heur_inlier_count"],
                "heur_bootstrap_spread": heur_scores["heur_bootstrap_spread"],
                "oracle": e_te,
            }
            for g_label, r_scores in gate_candidates.items():
                ch = compute_hybrid_gating_curve(
                    g_label, r_scores, e_te, deep_hor, c_ms, d_ms, fail_thresh=fail_thresh_hor, auc_max_thresh=0.25
                )
                cg = compute_hybrid_gating_curve(
                    g_label,
                    (g_te if g_label == "oracle" else r_scores),
                    g_te,
                    deep_grav,
                    c_ms,
                    d_ms,
                    fail_thresh=5.0,
                    auc_max_thresh=5.0,
                )
                curves_hor[g_label] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in asdict(ch).items()}
                curves_grav[g_label] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in asdict(cg).items()}
                ops_hor[g_label] = {
                    f"cov_{int(c*100)}": summarize_operating_point(ch, float(np.mean(e_te)), float(np.mean(deep_hor)), target_cov=c)
                    for c in (0.50, 0.60, 0.70, 0.80, 0.90)
                }
                ops_grav[g_label] = {
                    f"cov_{int(c*100)}": summarize_operating_point(cg, float(np.mean(g_te)), float(np.mean(deep_grav)), target_cov=c)
                    for c in (0.50, 0.60, 0.70, 0.80, 0.90)
                }

            hybrid_summary[lat_label] = {
                "classical_mean_hor": float(np.mean(e_te)),
                "classical_median_hor": float(np.median(e_te)),
                "deep_mean_hor": float(np.mean(deep_hor)),
                "deep_median_hor": float(np.median(deep_hor)),
                "classical_mean_grav": float(np.mean(g_te)),
                "classical_median_grav": float(np.median(g_te)),
                "deep_mean_grav": float(np.mean(deep_grav)),
                "deep_median_grav": float(np.median(deep_grav)),
                "classical_mean_ms": float(np.mean(c_ms)),
                "deep_mean_ms": float(np.mean(d_ms)),
                "curves_hor": curves_hor,
                "curves_grav": curves_grav,
                "operating_points_hor": ops_hor,
                "operating_points_grav": ops_grav,
            }

        # Two-Stage Uncertainty Cascade: Stage 1 (80% fast classical via p_fail) -> Stage 2 (abstain top 5% GeoCalib uncertainty)
        if "geocalib_grav_unc" in df_te.columns and df_te["geocalib_grav_unc"].notna().all():
            n_te = len(df_te)
            ord_p = np.argsort(p_te_primary)
            acc_80 = np.zeros(n_te, dtype=bool)
            acc_80[ord_p[: int(round(0.80 * n_te))]] = True
            hyb_e = np.where(acc_80, e_te, deep_hor)
            hyb_g = np.where(acc_80, g_te, deep_grav)
            fb_i = np.flatnonzero(~acc_80)
            unc_fb = df_te.iloc[fb_i]["geocalib_grav_unc"].to_numpy(dtype=np.float64)
            abstain_5 = fb_i[np.argsort(unc_fb)[::-1][: max(1, int(round(0.05 * n_te)))]]
            keep_95 = np.ones(n_te, dtype=bool)
            keep_95[abstain_5] = False
            hybrid_summary["two_stage_cascade_95cov"] = {
                "classical_cov_pct": 80.0,
                "geocalib_cov_pct": 15.0,
                "abstain_pct": 5.0,
                "total_system_cov_pct": float(100.0 * np.mean(keep_95)),
                "mean_hor_err": float(np.mean(hyb_e[keep_95])),
                "mean_grav_err_deg": float(np.mean(hyb_g[keep_95])),
                "error_reduction_vs_classical_pct": float(
                    100.0 * (np.mean(e_te) - np.mean(hyb_e[keep_95])) / max(np.mean(e_te), 1e-9)
                ),
            }

    # 6. Threshold sensitivity check (tau = 0.03, 0.05, 0.10, plus gravity > 5 deg)
    sensitivity_rows = []
    for label, target_arr in [
        ("hor>0.03", (df["horizon_err"].to_numpy() > 0.03).astype(int)),
        ("hor>0.05", (df["horizon_err"].to_numpy() > 0.05).astype(int)),
        ("hor>0.10", (df["horizon_err"].to_numpy() > 0.10).astype(int)),
        ("grav>5deg", (df["gravity_err_deg"].to_numpy() > 5.0).astype(int)),
    ]:
        y_s_tr = target_arr[idx_tr]
        y_s_ca = target_arr[idx_ca]
        y_s_te = target_arr[idx_te]
        est_s, is_reg_s = build_model_suite(seed=seed)[best_model_name]
        fm_s = fit_calibrated_model(
            f"sens_{label}", est_s, is_reg_s, df_tr, y_s_tr, e_tr, df_ca, y_s_ca, ALL_FEATURE_NAMES
        )
        p_s = fm_s.predict_calibrated(df_te, "platt")
        cs_s = calibration_summary(y_s_te, p_s, n_bins=12)
        sensitivity_rows.append(
            {
                "criterion": label,
                "fail_rate_pct": float(100.0 * np.mean(y_s_te)),
                **cs_s,
            }
        )

    # Save per-image test predictions for visual plotting and AR demo
    df_out = df_te.copy()
    df_out["y_fail_gt"] = y_te
    df_out["p_fail_raw"] = primary_fm.predict_raw(df_te)
    df_out["p_fail_cal"] = p_te_primary
    df_out["primary_model"] = best_model_name
    for m_name, fm in fitted_models.items():
        df_out[f"p_fail_{m_name}"] = fm.predict_calibrated(df_te, "platt")

    tag = f"{save_prefix}{dataset}"
    df_out.to_csv(results_root / f"test_predictions_{tag}.csv", index=False)
    pd.DataFrame(model_rows).to_csv(results_root / f"model_comparison_{tag}.csv", index=False)
    imp_df.to_csv(results_root / f"feature_importance_{tag}.csv", index=False)
    pd.DataFrame(conformal_dicts).to_csv(results_root / f"conformal_risk_{tag}.csv", index=False)

    return {
        "dataset": dataset,
        "n_total": int(len(df)),
        "n_train": int(len(df_tr)),
        "n_cal": int(len(df_ca)),
        "n_test": int(len(df_te)),
        "fail_rate_test_pct": float(100.0 * np.mean(y_te)),
        "primary_model": best_model_name,
        "fitted_primary": primary_fm,
        "model_comparison": model_rows,
        "reliability": reliability_data,
        "risk_coverage_hor": rc_curves_dict,
        "risk_coverage_grav": rc_grav_dict,
        "conformal_risk": conformal_dicts,
        "feature_ablations": feat_ablation_rows,
        "feature_importance_top15": imp_df.head(15).to_dict(orient="records"),
        "hybrid_gating": hybrid_summary,
        "threshold_sensitivity": sensitivity_rows,
    }


def evaluate_cross_dataset(
    src_name: str,
    fitted_src,
    df_tgt: pd.DataFrame,
    tgt_name: str,
    fail_thresh_hor: float = 0.05,
    seed: int = 42,
) -> dict:
    """Evaluate zero-shot cross-dataset transfer AND lightweight target recalibration (100 samples)."""
    y_tgt = (df_tgt["horizon_err"].to_numpy(dtype=np.float64) > fail_thresh_hor).astype(int)
    e_tgt = df_tgt["horizon_err"].to_numpy(dtype=np.float64)
    g_tgt = df_tgt["gravity_err_deg"].to_numpy(dtype=np.float64)

    # Zero-shot transfer (entire target dataset, zero target labels seen!)
    p_zs = fitted_src.predict_calibrated(df_tgt, "platt")
    cs_zs = calibration_summary(y_tgt, p_zs, n_bins=10)
    rc_zs = compute_risk_coverage(f"{src_name}->{tgt_name}", p_zs, e_tgt, y_tgt)
    heur_line = compute_heuristic_risk_scores(df_tgt)["heur_line_count"]
    rc_line = compute_risk_coverage("heur_line_count", heur_line, e_tgt, y_tgt)

    out = {
        "source": src_name,
        "target": tgt_name,
        "n_target": int(len(df_tgt)),
        "target_fail_rate_pct": float(100.0 * np.mean(y_tgt)),
        "zero_shot": {
            **cs_zs,
            "aurc_hor": rc_zs.aurc,
            "e_aurc_hor": rc_zs.e_aurc,
            "oracle_aurc_hor": rc_zs.oracle_aurc,
            "heur_line_aurc_hor": rc_line.aurc,
            "rc_coverages": rc_zs.coverages.tolist(),
            "rc_mean_risks": rc_zs.mean_risks.tolist(),
            "rc_fail_rates": rc_zs.fail_rates.tolist(),
        },
    }

    # Hybrid gating on zero-shot cross-dataset target if GeoCalib predictions exist
    if "geocalib_horizon_err" in df_tgt.columns and df_tgt["geocalib_horizon_err"].notna().sum() >= 50:
        valid_g = df_tgt["geocalib_horizon_err"].notna().to_numpy()
        deep_hor = df_tgt.loc[valid_g, "geocalib_horizon_err"].to_numpy(dtype=np.float64)
        c_ms = df_tgt.loc[valid_g, "total_time_ms"].to_numpy(dtype=np.float64)
        d_ms_cpu = df_tgt.loc[valid_g, "geocalib_cpu_latency_ms"].to_numpy(dtype=np.float64)
        ch = compute_hybrid_gating_curve(
            "zero_shot", p_zs[valid_g], e_tgt[valid_g], deep_hor, c_ms, d_ms_cpu, fail_thresh=fail_thresh_hor
        )
        out["zero_shot_hybrid_cov80"] = summarize_operating_point(
            ch, float(np.mean(e_tgt[valid_g])), float(np.mean(deep_hor)), target_cov=0.80
        )

    # Few-shot post-hoc target recalibration (Platt scaling only, 100 target labels; model weights frozen!)
    if len(df_tgt) >= 300:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(df_tgt))
        cal_i, eval_i = perm[:100], perm[100:]
        raw_cal = fitted_src.predict_raw(df_tgt.iloc[cal_i])
        raw_eval = fitted_src.predict_raw(df_tgt.iloc[eval_i])
        platt_tgt = PlattCalibrator().fit(raw_cal, y_tgt[cal_i])
        p_recal = platt_tgt.predict(raw_eval)
        cs_recal = calibration_summary(y_tgt[eval_i], p_recal, n_bins=10)
        out["recalibrated_100shot"] = cs_recal

    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Train & evaluate Person B calibrated failure prediction & gating.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["megadepth2k", "lamar2k"],
        help="Large datasets to train & evaluate in-domain + cross-dataset.",
    )
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    results_root = ROOT / cfg["paths"]["results_root"]
    seed = int(cfg["seed"])
    tau = float(cfg["failure_prediction"]["primary_horizon_thresh"])

    dfs: Dict[str, pd.DataFrame] = {}
    in_domain_results: Dict[str, dict] = {}
    fitted_by_ds = {}

    for ds in args.datasets:
        print(f"\n=== In-Domain Failure Prediction & Gating: {ds} ===", flush=True)
        df = load_merged_dataset(results_root, ds, uncalibrated=False)
        dfs[ds] = df
        res = evaluate_in_domain(df, ds, fail_thresh_hor=tau, seed=seed, results_root=results_root)
        fitted_by_ds[ds] = res.pop("fitted_primary")
        in_domain_results[ds] = res

        # Print headline summary
        pm = res["primary_model"]
        df_mc = pd.DataFrame(res["model_comparison"])
        row_pm = df_mc[(df_mc["model"] == pm) & (df_mc["calibration"] == "platt")].iloc[0]
        row_raw = df_mc[(df_mc["model"] == pm) & (df_mc["calibration"] == "raw")].iloc[0]
        row_lc = df_mc[df_mc["model"] == "heur_line_count"].iloc[0]
        print(
            f"  Primary Model: {pm} | Test n={res['n_test']} (fail rate={res['fail_rate_test_pct']:.1f}%)\n"
            f"    AUROC={row_pm['auroc']:.4f} AUPRC={row_pm['auprc']:.4f} | "
            f"ECE: {row_raw['ece']:.4f} (raw) -> {row_pm['ece']:.4f} (Platt) | Brier={row_pm['brier']:.4f}\n"
            f"    AURC(hor): {row_pm['aurc_hor']:.4f} (E-AURC={row_pm['e_aurc_hor']:.4f}) vs LineCount AURC={row_lc['aurc_hor']:.4f} vs Oracle={row_pm['oracle_aurc_hor']:.4f}",
            flush=True,
        )
        if "cpu" in res["hybrid_gating"]:
            op80 = res["hybrid_gating"]["cpu"]["operating_points_hor"]["ours_calibrated"]["cov_80"]
            op80_dev = res["hybrid_gating"]["device"]["operating_points_hor"]["ours_calibrated"]["cov_80"]
            print(
                f"    HEADLINE CLAIM @80% Coverage (20% GeoCalib fallback):\n"
                f"      Horizon Mean Error reduced by {op80['error_reduction_vs_classical_pct']:.1f}% "
                f"(recovers {op80['deep_gap_recovered_pct']:.1f}% of GeoCalib accuracy gain)\n"
                f"      CPU Compute: {op80['compute_pct_of_deep']:.1f}% of GeoCalib ({op80['speedup_vs_deep']:.2f}x faster, {op80['avg_latency_ms']:.1f} ms vs {res['hybrid_gating']['cpu']['deep_mean_ms']:.1f} ms)\n"
                f"      MPS/Dev Compute: {op80_dev['compute_pct_of_deep']:.1f}% of GeoCalib ({op80_dev['speedup_vs_deep']:.2f}x faster, {op80_dev['avg_latency_ms']:.1f} ms vs {res['hybrid_gating']['device']['deep_mean_ms']:.1f} ms)",
                flush=True,
            )

    # Also run uncalibrated single-image mode evaluation on each large dataset
    uncal_results: Dict[str, dict] = {}
    for ds in args.datasets:
        if (results_root / f"classical_features_{ds}_uncal.csv").exists():
            print(f"\n=== Uncalibrated Single-Image Mode (f=max(W,H)): {ds} ===", flush=True)
            df_u = load_merged_dataset(results_root, ds, uncalibrated=True)
            res_u = evaluate_in_domain(
                df_u, ds, fail_thresh_hor=tau, seed=seed, results_root=results_root, save_prefix="uncal_"
            )
            res_u.pop("fitted_primary")
            uncal_results[ds] = res_u
            pm_u = res_u["primary_model"]
            row_u = pd.DataFrame(res_u["model_comparison"])
            row_u = row_u[(row_u["model"] == pm_u) & (row_u["calibration"] == "platt")].iloc[0]
            print(
                f"  Uncalibrated {ds} ({pm_u}): Fail={res_u['fail_rate_test_pct']:.1f}% | "
                f"AUROC={row_u['auroc']:.4f} | ECE={row_u['ece']:.4f} | AURC={row_u['aurc_hor']:.4f}",
                flush=True,
            )

    # Cross-dataset transfer tests (bi-directional + transfer to YorkUrbanDB)
    print("\n=== Cross-Dataset Generalization Tests ===", flush=True)
    if (results_root / "classical_features_york_urban.csv").exists():
        dfs["york_urban"] = load_merged_dataset(results_root, "york_urban", uncalibrated=False)

    cross_results = []
    cross_rows = []
    for src_ds, fitted_src in fitted_by_ds.items():
        for tgt_ds, df_tgt in dfs.items():
            if src_ds == tgt_ds:
                continue
            cr = evaluate_cross_dataset(src_ds, fitted_src, df_tgt, tgt_ds, fail_thresh_hor=tau, seed=seed)
            cross_results.append(cr)
            zs = cr["zero_shot"]
            recal_ece = cr.get("recalibrated_100shot", {}).get("ece", float("nan"))
            cross_rows.append(
                {
                    "source": src_ds,
                    "target": tgt_ds,
                    "n_target": cr["n_target"],
                    "target_fail_rate_pct": cr["target_fail_rate_pct"],
                    "zero_shot_auroc": zs["auroc"],
                    "zero_shot_auprc": zs["auprc"],
                    "zero_shot_ece": zs["ece"],
                    "recal_100shot_ece": recal_ece,
                    "zero_shot_aurc": zs["aurc_hor"],
                    "heur_line_aurc": zs["heur_line_aurc_hor"],
                    "oracle_aurc": zs["oracle_aurc_hor"],
                }
            )
            print(
                f"  {src_ds:12s} -> {tgt_ds:12s} (n={cr['n_target']:4d}) | Zero-Shot AUROC={zs['auroc']:.4f} "
                f"ECE={zs['ece']:.4f} (100-shot recal ECE={recal_ece:.4f}) | "
                f"AURC={zs['aurc_hor']:.4f} vs LineCount={zs['heur_line_aurc_hor']:.4f}",
                flush=True,
            )

    pd.DataFrame(cross_rows).to_csv(results_root / "cross_dataset_summary.csv", index=False)

    # Strict Temporal-Block & Scene-Disjoint Leakage Audit
    print("\n=== Strict Temporal-Block & Scene-Disjoint Leakage Audit ===", flush=True)
    disjoint_audit = {}
    if "lamar2k" in dfs:
        df_l = dfs["lamar2k"].copy()
        df_l["_ts"] = df_l["image_id"].astype(np.int64)
        df_l = df_l.sort_values("_ts").reset_index(drop=True)
        yl = (df_l["horizon_err"].to_numpy() > tau).astype(int)
        el = df_l["horizon_err"].to_numpy()
        n_l = len(df_l)
        i1, i2 = int(0.50 * n_l), int(0.75 * n_l)
        est_l, is_reg_l = build_model_suite(seed=seed)["calibrated_ensemble"]
        fm_l = fit_calibrated_model(
            "temporal_block", est_l, is_reg_l, df_l.iloc[:i1], yl[:i1], el[:i1], df_l.iloc[i1:i2], yl[i1:i2], ALL_FEATURE_NAMES
        )
        pl = fm_l.predict_calibrated(df_l.iloc[i2:], "platt")
        csl = calibration_summary(yl[i2:], pl, n_bins=10)
        rcl = compute_risk_coverage("temporal_block", pl, el[i2:], yl[i2:])
        disjoint_audit["lamar2k_temporal_block"] = {**csl, "aurc_hor": rcl.aurc, "n_test": int(n_l - i2)}
        print(f"  LaMAR2k Temporal-Disjoint Trajectory Block (n={n_l - i2}): AUROC={csl['auroc']:.4f} ECE={csl['ece']:.4f} AURC={rcl.aurc:.4f}", flush=True)

    md_meta_path = ROOT / cfg["paths"]["data_root"] / "megadepth2k" / "images.csv"
    if "megadepth2k" in dfs and md_meta_path.exists():
        from sklearn.model_selection import GroupShuffleSplit
        df_m = dfs["megadepth2k"].copy()
        meta_m = pd.read_csv(md_meta_path)
        meta_m["image_id"] = meta_m["fname"].apply(lambda s: Path(str(s)).stem)
        df_m = df_m.merge(meta_m[["image_id", "scene"]], on="image_id", how="left")
        ym = (df_m["horizon_err"].to_numpy() > tau).astype(int)
        em = df_m["horizon_err"].to_numpy()
        gss1 = GroupShuffleSplit(n_splits=1, test_size=0.35, random_state=seed)
        tr_idx, rest_idx = next(gss1.split(df_m, groups=df_m["scene"]))
        df_rest = df_m.iloc[rest_idx].reset_index(drop=True)
        ym_rest, em_rest = ym[rest_idx], em[rest_idx]
        if df_rest["scene"].nunique() >= 2:
            gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed + 1)
            ca_i, te_i = next(gss2.split(df_rest, groups=df_rest["scene"]))
        else:
            half = len(df_rest) // 2
            ca_i, te_i = np.arange(half), np.arange(half, len(df_rest))
        est_m, is_reg_m = build_model_suite(seed=seed)["calibrated_ensemble"]
        fm_m = fit_calibrated_model(
            "scene_disjoint", est_m, is_reg_m, df_m.iloc[tr_idx], ym[tr_idx], em[tr_idx], df_rest.iloc[ca_i], ym_rest[ca_i], ALL_FEATURE_NAMES
        )
        pm_s = fm_m.predict_calibrated(df_rest.iloc[te_i], "platt")
        csm = calibration_summary(ym_rest[te_i], pm_s, n_bins=10)
        rcm = compute_risk_coverage("scene_disjoint", pm_s, em_rest[te_i], ym_rest[te_i])
        disjoint_audit["megadepth2k_scene_disjoint"] = {
            **csm,
            "aurc_hor": rcm.aurc,
            "n_test": int(len(te_i)),
            "unseen_scenes": int(df_rest.iloc[te_i]["scene"].nunique()),
        }
        print(
            f"  MegaDepth2k Unseen-Landmark Scene-Disjoint (n={len(te_i)}, scenes={df_rest.iloc[te_i]['scene'].nunique()}): "
            f"AUROC={csm['auroc']:.4f} ECE={csm['ece']:.4f} AURC={rcm.aurc:.4f}",
            flush=True,
        )

    full_payload = {
        "config": cfg,
        "in_domain": in_domain_results,
        "uncalibrated_mode": uncal_results,
        "cross_dataset": cross_results,
        "disjoint_split_audit": disjoint_audit,
    }
    with open(results_root / "gate_evaluation_full.json", "w") as f:
        json.dump(full_payload, f, indent=2)

    print(f"\n[DONE] Saved complete Person B evaluation suite to {results_root / 'gate_evaluation_full.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
