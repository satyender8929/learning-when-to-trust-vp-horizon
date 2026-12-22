#!/usr/bin/env python3
"""
Generate publication-quality vector PDF + 300 DPI PNG figures from real experimental results.

Figures created in `figures/`:
  0. fig0_pipeline_overview.(pdf|png)       — End-to-end gated classical-neural AR architecture diagram
  1. fig1_research_gap.(pdf|png)            — Silent failure vs line count + heavy error tail CDF
  2. fig2_ransac_ablations.(pdf|png)        — YorkUrbanDB VP accuracy curves + cross-dataset RANSAC ablations
  3. fig3_calibration_reliability.(pdf|png) — ROC comparison + before/after probability calibration reliability
  4. fig4_risk_coverage_pareto.(pdf|png)    — Centerpiece: Risk-Coverage Curve + Accuracy-vs-Compute Pareto Frontier
  5. fig5_ablations_cross_conformal.(pdf|png) — Feature importances, cross-dataset zero-shot transfer & conformal safety
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, auc

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

# Cohesive Okabe-Ito academic colorblind-safe palette
PAL = {
    "navy": "#1B365D",
    "blue": "#0072B2",
    "cyan": "#33BBEE",
    "green": "#009E73",
    "amber": "#E69F00",
    "red": "#D55E00",
    "purple": "#AA3377",
    "slate": "#5C6773",
    "light_gray": "#E5E9F0",
}

GROUP_COLORS = {
    "line_stats": PAL["slate"],
    "ransac_consensus": PAL["blue"],
    "stability_conditioning": PAL["red"],
    "scene_structure": PAL["green"],
    "geometric_priors": PAL["purple"],
}

NICE_FEAT_NAMES = {
    "boot_up_spread_mean_deg": "Bootstrap Zenith Spread (Mean)",
    "boot_up_spread_max_deg": "Bootstrap Zenith Spread (Max)",
    "boot_up_spread_std_deg": "Bootstrap Zenith Spread (Std)",
    "boot_hor_spread": "Bootstrap Horizon Spread",
    "inlier_ratio_length": "Inlier Length Fraction",
    "inlier_ratio_count": "Inlier Count Fraction",
    "inlier_count_total": "Total RANSAC Inliers",
    "msac_score_norm": "Normalized MSAC Score",
    "score_margin_ratio": "Top-1 vs Top-2 Score Margin",
    "second_vp_support_ratio": "2nd-VP Support Ratio",
    "vert_inlier_len_ratio": "Vertical VP Length Ratio",
    "vert_inlier_count": "Vertical VP Inliers",
    "horiz_len_ratio": "Horizontal VP Length Ratio",
    "horiz_max_inlier_count": "Dominant Horiz. VP Inliers",
    "horiz_min_inlier_count": "Minor Horiz. VP Inliers",
    "log_fisher_eig_min": "log(Fisher Hessian Min Eig)",
    "log_fisher_eig_max": "log(Fisher Hessian Max Eig)",
    "log_fisher_cond": "log(Fisher Condition Num.)",
    "log_vp_cond_vert": "log(Vert. VP Normal Cond.)",
    "log_vp_cond_horiz_min": "log(Horiz. VP Normal Cond.)",
    "abs_roll_pred_deg": "Predicted |Roll| (deg)",
    "abs_pitch_pred_deg": "Predicted |Pitch| (deg)",
    "horizon_y_center_norm": "Predicted Horizon Height",
    "horizon_abs_slope": "Predicted Horizon Slope",
    "orient_entropy": "Line Orientation Entropy",
    "n_segments": "Detected Line Count",
    "log_n_segments": "log(Line Count)",
    "sum_len_norm": "Total Normalized Line Length",
    "mean_len_norm": "Mean Normalized Line Length",
    "p90_len_norm": "P90 Line Length",
    "max_len_norm": "Max Line Length",
    "spatial_grid_coverage": "Spatial Line Coverage (4x4)",
    "coherence_mean": "Structure Tensor Coherence",
    "coherence_std": "Coherence Std",
    "edge_density_total": "Canny Edge Density",
    "edge_density_top": "Upper-Half Edge Density",
    "edge_density_bottom": "Lower-Half Edge Density",
    "edge_density_top_bottom_ratio": "Top/Bottom Edge Ratio",
    "laplacian_sharpness": "Laplacian Sharpness",
    "residual_median_deg": "Median Inlier Residual",
    "residual_iqr_deg": "Inlier Residual IQR",
    "residual_p90_deg": "P90 Inlier Residual",
    "n_long_005": "Long Lines (>5% diag)",
    "n_long_010": "Long Lines (>10% diag)",
    "n_long_015": "Long Lines (>15% diag)",
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.fontsize": 8.2,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#CCCCCC",
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.dpi": 300,
        }
    )


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIGURES / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  [SAVED] {stem}.png & .pdf")


def fig1_research_gap() -> None:
    """Plot Error vs Detected Line Count + Silent Failure Heavy-Tail Survival Curve."""
    datasets_avail = [ds for ds in ["lamar2k", "megadepth2k"] if (RESULTS / f"classical_features_{ds}.csv").exists()]
    n_cols = 2
    fig, axes = plt.subplots(1, n_cols, figsize=(11.2, 4.1))

    # Panel (a): Error vs Number of Detected Lines on primary dataset(s)
    ax = axes[0]
    ds_main = "megadepth2k" if "megadepth2k" in datasets_avail else datasets_avail[0]
    df_m = pd.read_csv(RESULTS / f"classical_features_{ds_main}.csv")
    df_l = pd.read_csv(RESULTS / "classical_features_lamar2k.csv") if "lamar2k" in datasets_avail else df_m

    # Scatter subsample of LaMAR + MegaDepth to show real density cleanly
    rng = np.random.default_rng(42)
    for df_cur, label, col, alpha in [
        (df_l, "LaMAR2k (AR Phone)", PAL["blue"], 0.28),
        (df_m, "MegaDepth2k (In-the-Wild)", PAL["red"], 0.25),
    ] if len(datasets_avail) == 2 else [(df_l, "LaMAR2k (AR Phone)", PAL["blue"], 0.35)]:
        n_seg = df_cur["n_segments"].to_numpy()
        err = df_cur["horizon_err"].to_numpy()
        idx = rng.choice(len(df_cur), size=min(800, len(df_cur)), replace=False)
        ax.scatter(n_seg[idx], err[idx], s=11, color=col, alpha=alpha, edgecolors="none", rasterized=True)

        # Binned median and P90 trend lines
        bins = np.array([0, 15, 30, 50, 80, 120, 170, 230, 310])
        xs, meds, p90s = [], [], []
        for b0, b1 in zip(bins[:-1], bins[1:]):
            m = (n_seg >= b0) & (n_seg < b1)
            if np.sum(m) >= 12:
                xs.append(float(np.median(n_seg[m])))
                meds.append(float(np.median(err[m])))
                p90s.append(float(np.percentile(err[m], 90)))
        ax.plot(xs, meds, "-o", color=col, lw=2.2, ms=4.5, label=f"{label}: Median")
        ax.plot(xs, p90s, "--s", color=col, lw=1.6, ms=3.8, alpha=0.85, label=f"{label}: 90th Pct.")

    ax.axhline(0.05, color="#222222", ls=":", lw=1.4, label=r"Failure Threshold ($\tau=0.05$)")
    ax.set_xlabel("Number of Detected Hough Line Segments ($N_{\\mathrm{lines}}$)")
    ax.set_ylabel("Normalized Horizon Error ($E_{\\mathrm{hor}}$)")
    ax.set_title("(a) Silent Failure vs. Line Count: Scarce Lines Fail, Yet High $N$ Still Fails")
    ax.set_xlim(-5, 310)
    ax.set_ylim(-0.02, 1.03)
    ax.annotate(
        "Foliage / clutter:\n150+ lines, still fails!\n(Line count alone fails)",
        xy=(265, 0.50),
        xytext=(78, 0.55),
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFF8E7", ec=PAL["amber"], lw=0.9),
        arrowprops=dict(arrowstyle="->", color=PAL["amber"], lw=1.2),
    )
    ax.legend(loc="upper right", fontsize=7.5, ncol=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel (b): Heavy-tail Error Survival Curve P(E_hor > t) comparing Classical V0, V3 vs GeoCalib
    ax = axes[1]
    ts = np.linspace(0.0, 0.50, 200)
    for ds_name, ds_label, ls_style in [("lamar2k", "LaMAR2k (AR)", "-"), ("megadepth2k", "MegaDepth2k (Wild)", "--")]:
        c_path = RESULTS / f"classical_features_{ds_name}.csv"
        g_path = RESULTS / f"geocalib_{ds_name}.csv"
        ab_path = RESULTS / f"classical_ablation_matched_{ds_name}.csv"
        if not c_path.exists():
            continue
        df_c = pd.read_csv(c_path)
        e_v3 = df_c["horizon_err"].to_numpy()
        ax.plot(ts, [100.0 * np.mean(e_v3 > t) for t in ts], ls=ls_style, color=PAL["red"], lw=2.2,
                label=f"Classical V3 — {ds_label} (med={np.median(e_v3):.3f}, mean={np.mean(e_v3):.3f})")
        if ab_path.exists() and ds_name == "lamar2k":
            df_ab = pd.read_csv(ab_path)
            e_v0 = df_ab[df_ab["variant"] == "baseline"]["horizon_err"].to_numpy()
            ax.plot(ts, [100.0 * np.mean(e_v0 > t) for t in ts], ls=":", color=PAL["slate"], lw=1.7,
                    label=f"Classical V0 Baseline — {ds_label} (mean={np.mean(e_v0):.3f})")
        if g_path.exists():
            df_g = pd.read_csv(g_path)
            e_gc = df_g["geocalib_horizon_err"].to_numpy()
            ax.plot(ts, [100.0 * np.mean(e_gc > t) for t in ts], ls=ls_style, color=PAL["green"], lw=2.1,
                    label=f"GeoCalib (Deep) — {ds_label} (mean={np.mean(e_gc):.3f})")

    ax.axvline(0.05, color="#222222", ls=":", lw=1.2)
    ax.set_xlabel("Horizon Error Threshold $t$ (fraction of image height)")
    ax.set_ylabel("Frames Exceeding Error $t$ (%)")
    ax.set_title("(b) Silent Catastrophic Failure Tail: Classical vs. GeoCalib")
    ax.set_xlim(0.0, 0.50)
    ax.set_ylim(0, 72)
    ax.legend(loc="upper right", fontsize=7.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    save_fig(fig, "fig1_research_gap")


def fig2_ransac_ablations() -> None:
    """YorkUrbanDB VP Cumulative Accuracy + Cross-Dataset RANSAC Ablation Bars."""
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.1))

    # Panel (a): YorkUrbanDB VP accuracy curve (0 to 10 deg)
    ax = axes[0]
    yud_ab = pd.read_csv(RESULTS / "classical_ablation_matched_york_urban.csv")
    sum_df = pd.read_csv(RESULTS / "classical_ablations_summary.csv")
    var_specs = [
        ("baseline", "V0: Baseline RANSAC (Unweighted)", PAL["slate"], ":"),
        ("length_msac", "V1: +Length-Weighted MSAC", PAL["amber"], "-."),
        ("manhattan_ortho", "V2: +Manhattan SO(3) 3-Line", PAL["blue"], "--"),
        ("irls_full", "V3: +so(3) Huber-IRLS (Ours)", PAL["red"], "-"),
    ]
    ths = np.linspace(0.0, 10.0, 200)
    for var, label, col, ls in var_specs:
        sub = yud_ab[yud_ab["variant"] == var]
        vp_errs = np.concatenate([sub["vp_err_0_deg"].to_numpy(), sub["vp_err_1_deg"].to_numpy(), sub["vp_err_2_deg"].to_numpy()])
        acc = [100.0 * np.mean(vp_errs <= t) for t in ths]
        srow = sum_df[(sum_df["dataset"] == "york_urban") & (sum_df["variant"] == var)].iloc[0]
        ax.plot(
            ths,
            acc,
            color=col,
            ls=ls,
            lw=2.3,
            label=f"{label}\n   (med={srow['vp_median_deg']:.2f}°, AA@3°={srow['vp_aa3_pct']:.1f}%, AA@10°={srow['vp_aa10_pct']:.1f}%)",
        )
    ax.set_xlabel("Vanishing-Point Angular Error Threshold (degrees)")
    ax.set_ylabel("Vanishing Points Within Threshold (%)")
    ax.set_title("(a) YorkUrbanDB Vanishing-Point Accuracy (Progressive RANSAC Ablation)")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 100)
    ax.legend(loc="lower right", fontsize=7.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel (b): Horizon AUC@0.25 across YorkUrbanDB, LaMAR2k, MegaDepth2k (V0..V3 + GeoCalib)
    ax = axes[1]
    gc_sum = pd.read_csv(RESULTS / "geocalib_summary.csv") if (RESULTS / "geocalib_summary.csv").exists() else pd.DataFrame()
    ds_list = [d for d in ["york_urban", "lamar2k", "megadepth2k"] if d in set(sum_df["dataset"])]
    ds_nice = {"york_urban": "YorkUrbanDB\n(Urban VP)", "lamar2k": "LaMAR2k\n(AR Phone)", "megadepth2k": "MegaDepth2k\n(In-the-Wild)"}
    methods = [
        ("baseline", "V0 Baseline", PAL["slate"]),
        ("length_msac", "V1 +Length MSAC", PAL["amber"]),
        ("manhattan_ortho", "V2 +SO(3) Ortho", PAL["blue"]),
        ("irls_full", "V3 +IRLS (Ours)", PAL["red"]),
        ("geocalib", "GeoCalib (Deep)", PAL["green"]),
    ]
    x = np.arange(len(ds_list))
    w = 0.155
    for m_i, (m_key, m_lbl, col) in enumerate(methods):
        vals = []
        for ds in ds_list:
            if m_key == "geocalib":
                r = gc_sum[gc_sum["dataset"] == ds]
                vals.append(float(r.iloc[0]["horizon_auc_025_pct"]) if len(r) else 0.0)
            else:
                r = sum_df[(sum_df["dataset"] == ds) & (sum_df["variant"] == m_key)]
                vals.append(float(r.iloc[0]["horizon_auc_025_pct"]) if len(r) else 0.0)
        bars = ax.bar(x + (m_i - 2) * w, vals, width=w * 0.92, color=col, label=m_lbl, edgecolor="white", lw=0.6)
        for b, v in zip(bars, vals):
            if v > 0:
                ax.text(b.get_x() + b.get_width() / 2.0, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([ds_nice[d] for d in ds_list], fontsize=8.8)
    ax.set_ylabel("Horizon Accuracy AUC@0.25 (%)")
    ax.set_title("(b) Horizon Accuracy Progression Across All 3 Benchmarks")
    ax.set_ylim(0, 108)
    ax.legend(loc="upper right", ncol=2, fontsize=7.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    save_fig(fig, "fig2_ransac_ablations")


def fig3_calibration_reliability(gate_data: dict) -> None:
    """Failure-Detection ROC + Reliability Diagrams Before/After Calibration."""
    # Show MegaDepth2k if available, else LaMAR2k; actually show BOTH datasets in a crisp 1x2!
    ds_avail = list(gate_data["in_domain"].keys())
    ds_show = "lamar2k" if "lamar2k" in ds_avail else ds_avail[0]
    ds_alt = [d for d in ds_avail if d != ds_show]
    ds_second = ds_alt[0] if ds_alt else None

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.1))

    # Panel (a): ROC curves on primary dataset (learned models vs heuristic baselines)
    ax = axes[0]
    df_te = pd.read_csv(RESULTS / f"test_predictions_{ds_show}.csv")
    y_true = df_te["y_fail_gt"].to_numpy()
    pm = gate_data["in_domain"][ds_show]["primary_model"]

    pm_nice = {"calibrated_ensemble": "Calibrated Ensemble", "hgb_classifier": "Calibrated HistGBM", "logistic_l2": "Calibrated Logistic (L2)"}.get(pm, pm)
    roc_specs = [
        (f"p_fail_{pm}", f"Ours: {pm_nice}", PAL["red"], "-", 2.5),
        ("p_fail_random_forest", "Random Forest (Calibrated)", PAL["blue"], "--", 1.8),
        ("p_fail_mlp_meta", "PyTorch MLP Meta-Predictor", PAL["purple"], "-.", 1.7),
        ("p_fail_logistic_l2", "Logistic Regression (L2)", PAL["green"], ":", 1.8),
        ("boot_up_spread_mean_deg", "Heuristic: Bootstrap Spread", PAL["amber"], "--", 1.6),
        ("neg_inliers", "Heuristic: Inlier Count", PAL["cyan"], ":", 1.5),
        ("neg_lines", "Heuristic: Line Count Only", PAL["slate"], ":", 1.5),
    ]
    df_te["neg_inliers"] = -df_te["inlier_count_total"]
    df_te["neg_lines"] = -df_te["n_segments"]

    for col_name, lbl, col, ls, lw in roc_specs:
        if col_name not in df_te.columns:
            continue
        fpr, tpr, _ = roc_curve(y_true, df_te[col_name].to_numpy())
        roc_a = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=col, ls=ls, lw=lw, label=f"{lbl} (AUROC={roc_a:.3f})")

    ax.plot([0, 1], [0, 1], color="#AAAAAA", ls="--", lw=1.0)
    ds_lbl = "LaMAR2k (AR)" if ds_show == "lamar2k" else "MegaDepth2k (Wild)"
    ax.set_xlabel("False Positive Rate (Unnecessary Fallbacks)")
    ax.set_ylabel("True Positive Rate (Caught Classical Failures)")
    ax.set_title(f"(a) Failure Detection ROC on {ds_lbl} Test Split")
    ax.legend(loc="lower right", fontsize=7.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel (b): Reliability diagram BEFORE vs AFTER calibration on BOTH datasets (or Raw vs Platt vs Isotonic)
    ax = axes[1]
    ax.plot([0, 1], [0, 1], color="#333333", ls="--", lw=1.3, label="Perfect Calibration ($y=x$)")
    mc_df = pd.DataFrame(gate_data["in_domain"][ds_show]["model_comparison"])
    rel = gate_data["in_domain"][ds_show]["reliability"][pm]

    cal_specs = [
        ("raw", "Uncalibrated Raw", PAL["slate"], ":o"),
        ("platt", "Platt Scaling (Ours)", PAL["red"], "-s"),
        ("isotonic", "Isotonic Regression", PAL["blue"], "--^"),
    ]
    for c_key, c_lbl, col, fmt in cal_specs:
        bc = np.array(rel[c_key]["bin_conf"], dtype=float)
        ba = np.array(rel[c_key]["bin_acc"], dtype=float)
        cnts = np.array(rel[c_key]["bin_counts"], dtype=float)
        valid = np.isfinite(bc) & np.isfinite(ba) & (cnts >= 3)
        row_m = mc_df[(mc_df["model"] == pm) & (mc_df["calibration"] == c_key)].iloc[0]
        ax.plot(
            bc[valid],
            ba[valid],
            fmt,
            color=col,
            lw=2.0,
            ms=5.5,
            label=f"{c_lbl} — {ds_lbl} (ECE={row_m['ece']:.3f}, Brier={row_m['brier']:.3f})",
        )

    # Also plot Platt-calibrated curve of the second dataset if available!
    if ds_second is not None:
        pm2 = gate_data["in_domain"][ds_second]["primary_model"]
        rel2 = gate_data["in_domain"][ds_second]["reliability"][pm2]["platt"]
        mc2 = pd.DataFrame(gate_data["in_domain"][ds_second]["model_comparison"])
        row2 = mc2[(mc2["model"] == pm2) & (mc2["calibration"] == "platt")].iloc[0]
        bc2 = np.array(rel2["bin_conf"], dtype=float)
        ba2 = np.array(rel2["bin_acc"], dtype=float)
        cnt2 = np.array(rel2["bin_counts"], dtype=float)
        v2 = np.isfinite(bc2) & np.isfinite(ba2) & (cnt2 >= 3)
        ds2_lbl = "MegaDepth2k (Wild)" if ds_second == "megadepth2k" else "LaMAR2k (AR)"
        ax.plot(
            bc2[v2],
            ba2[v2],
            "-D",
            color=PAL["green"],
            lw=2.0,
            ms=5.0,
            label=f"Platt Scaling — {ds2_lbl} (ECE={row2['ece']:.3f}, Brier={row2['brier']:.3f})",
        )

    ax.set_xlabel("Predicted Failure Probability $\\hat{p}_{\\mathrm{fail}}$")
    ax.set_ylabel("Observed Empirical Failure Rate")
    ax.set_title("(b) Reliability Diagram: Post-Hoc Calibration Accuracy")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.legend(loc="upper left", fontsize=7.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    save_fig(fig, "fig3_calibration_reliability")


def fig4_risk_coverage_pareto(gate_data: dict) -> None:
    """CENTERPIECE FIGURE: Selective Risk-Coverage Curve + Hybrid Gated Accuracy vs Compute Pareto."""
    ds_avail = list(gate_data["in_domain"].keys())
    # If both datasets exist, make a rich 2x2 or 1x2! A 2-row x 2-col figure showing BOTH LaMAR2k (AR)
    # and MegaDepth2k (In-the-Wild) side-by-side is SO convincing for a 5-page report & talk!
    n_rows = len(ds_avail)
    fig, axes = plt.subplots(n_rows, 2, figsize=(11.5, 4.15 * n_rows))
    if n_rows == 1:
        axes = axes[None, :]

    for r_idx, ds in enumerate(ds_avail):
        d = gate_data["in_domain"][ds]
        pm = d["primary_model"]
        ds_title = "LaMAR2k (Real AR Phone)" if ds == "lamar2k" else "MegaDepth2k (In-the-Wild SfM)"

        # Left column: Risk-Coverage Curve (Selective Abstention)
        ax = axes[r_idx, 0]
        rc = d["risk_coverage_hor"]
        rc_specs = [
            ("heur_line_count", "Heuristic: Line Count", PAL["slate"], ":", 1.7),
            ("heur_inlier_count", "Heuristic: Inlier Count", PAL["cyan"], "-.", 1.7),
            ("heur_bootstrap_spread", "Heuristic: Bootstrap Spread", PAL["amber"], "--", 1.8),
            ("logistic_l2", "Calibrated Logistic (L2)", PAL["blue"], "--", 1.8),
            (pm, "Ours: Calibrated Failure Gate", PAL["red"], "-", 2.6),
            ("oracle", "Oracle (Theoretical Lower Bound)", "#222222", ":", 1.8),
        ]
        for key, lbl, col, ls, lw in rc_specs:
            if key not in rc:
                continue
            cov = np.array(rc[key]["coverages"]) * 100.0
            mr = np.array(rc[key]["mean_risks"])
            aurc_v = rc[key]["aurc"]
            ax.plot(cov, mr, color=col, ls=ls, lw=lw, label=f"{lbl} (AURC={aurc_v:.4f})")

        # Mark 80% coverage line
        ax.axvline(80.0, color=PAL["navy"], ls=":", lw=1.1, alpha=0.7)
        cov_ours = np.array(rc[pm]["coverages"])
        mr_ours = np.array(rc[pm]["mean_risks"])
        idx80 = int(np.argmin(np.abs(cov_ours - 0.80)))
        full_err = float(mr_ours[-1])
        err80 = float(mr_ours[idx80])
        red80 = 100.0 * (full_err - err80) / max(full_err, 1e-9)
        ax.scatter([80.0], [err80], color=PAL["red"], s=55, zorder=6, edgecolor="white", lw=1.0)
        rc_xytext = (58.0, err80 + 0.28 * full_err) if r_idx == 0 else (55.0, 0.09 * full_err)
        ax.annotate(
            f"@80% Cov:\n-{red80:.0f}% risk",
            xy=(80.0, err80),
            xytext=rc_xytext,
            fontsize=7.6,
            fontweight="bold",
            color=PAL["red"],
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=PAL["red"], lw=0.9),
            arrowprops=dict(arrowstyle="->", color=PAL["red"], lw=1.1),
        )

        ax.set_xlabel("Coverage (% of Frames Handled by Classical Pipeline)")
        ax.set_ylabel("Selective Mean Horizon Error ($E_{\\mathrm{hor}}$)")
        ax.set_title(f"({chr(97 + 2*r_idx)}) {ds_title}: Risk–Coverage Curve")
        ax.set_xlim(10, 101)
        ax.set_ylim(0, full_err * 1.15)
        ax.legend(loc="upper left", fontsize=7.2)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # Right column: Hybrid Gated System Accuracy vs Compute (CPU latency Pareto Frontier)
        ax = axes[r_idx, 1]
        if "cpu" in d["hybrid_gating"]:
            hg = d["hybrid_gating"]["cpu"]
            hg_dev = d["hybrid_gating"]["device"]
            c_full_lat = hg["classical_mean_ms"]
            d_full_lat = hg["deep_mean_ms"]
            c_full_err = hg["classical_mean_hor"]
            d_full_err = hg["deep_mean_hor"]

            hyb_specs = [
                ("heur_line_count", "Line-Count Gate + GeoCalib", PAL["slate"], ":", 1.7),
                ("heur_bootstrap_spread", "Bootstrap-Spread Gate + GeoCalib", PAL["amber"], "--", 1.8),
                ("ours_calibrated", "Ours: Calibrated Gate + GeoCalib", PAL["red"], "-", 2.6),
                ("oracle", "Oracle Gate + GeoCalib", "#222222", ":", 1.7),
            ]
            for key, lbl, col, ls, lw in hyb_specs:
                curve = hg["curves_hor"][key]
                comp_pct = np.array(curve["compute_ratio_vs_deep"]) * 100.0
                herr = np.array(curve["hybrid_mean_err"])
                ax.plot(comp_pct, herr, color=col, ls=ls, lw=lw, label=lbl)

            # Highlight endpoint anchors: Classical Only & GeoCalib Only
            ax.scatter([100.0 * c_full_lat / d_full_lat], [c_full_err], marker="s", s=65, color=PAL["navy"], zorder=7, label=f"Classical Only ({c_full_lat:.0f} ms)")
            ax.scatter([100.0], [d_full_err], marker="^", s=70, color=PAL["green"], zorder=7, label=f"GeoCalib Only ({d_full_lat:.0f} ms CPU)")

            # Star callout at 80% classical coverage (20% GeoCalib fallback)
            op80 = hg["operating_points_hor"]["ours_calibrated"]["cov_80"]
            op80_mps = hg_dev["operating_points_hor"]["ours_calibrated"]["cov_80"]
            ax.scatter([op80["compute_pct_of_deep"]], [op80["hybrid_mean_err"]], marker="*", s=180, color=PAL["red"], edgecolor="black", lw=0.7, zorder=8)
            pareto_xytext = (38.0, d_full_err + 0.45 * (c_full_err - d_full_err)) if r_idx == 0 else (33.0, 0.055 * c_full_err)
            ax.annotate(
                f"80% Cov. Operating Point\n"
                f"Error: -{op80['error_reduction_vs_classical_pct']:.1f}% vs Classical\n"
                f"({op80['deep_gap_recovered_pct']:.0f}% of Deep gain)\n"
                f"Compute: {op80['compute_pct_of_deep']:.1f}% CPU ({op80['speedup_vs_deep']:.1f}x faster)\n"
                f"         {op80_mps['compute_pct_of_deep']:.1f}% MPS ({op80_mps['speedup_vs_deep']:.1f}x faster)",
                xy=(op80["compute_pct_of_deep"], op80["hybrid_mean_err"]),
                xytext=pareto_xytext,
                fontsize=7.3,
                fontweight="bold",
                color=PAL["navy"],
                bbox=dict(boxstyle="round,pad=0.32", fc="#FFF5F0", ec=PAL["red"], lw=1.0),
                arrowprops=dict(arrowstyle="->", color=PAL["red"], lw=1.2),
            )

            ax.set_xlabel("Relative Compute Cost (% of GeoCalib-Only CPU Latency)")
            ax.set_ylabel("Hybrid System Mean Horizon Error ($E_{\\mathrm{hor}}$)")
            ax.set_title(f"({chr(98 + 2*r_idx)}) {ds_title}: Hybrid Accuracy vs. Compute Pareto")
            ax.set_xlim(-2, 105)
            ax.set_ylim(0, c_full_err * 1.15)
            ax.legend(loc="upper right", fontsize=7.0)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

    plt.tight_layout()
    save_fig(fig, "fig4_risk_coverage_pareto")


def fig5_ablations_cross_conformal(gate_data: dict) -> None:
    """Feature Importances, Cross-Dataset Zero-Shot Transfer, and Conformal Selective Risk Safety."""
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.1))
    ds_avail = list(gate_data["in_domain"].keys())
    ds_primary = "lamar2k" if "lamar2k" in ds_avail else ds_avail[0]

    # Map feature -> group for coloring
    from src.learning.features import FEATURE_GROUPS
    feat_to_grp = {f: g for g, flist in FEATURE_GROUPS.items() for f in flist}

    # Panel (a): Top-10 Permutation Feature Importances
    ax = axes[0]
    imp_df = pd.read_csv(RESULTS / f"feature_importance_{ds_primary}.csv").head(10).iloc[::-1]
    labels = [NICE_FEAT_NAMES.get(f, f) for f in imp_df["feature"]]
    colors = [GROUP_COLORS.get(feat_to_grp.get(f, "line_stats"), PAL["slate"]) for f in imp_df["feature"]]
    ax.barh(range(len(imp_df)), imp_df["importance_mean"], xerr=imp_df["importance_std"], color=colors, edgecolor="white", capsize=2.5, height=0.72)
    ax.set_yticks(range(len(imp_df)))
    ax.set_yticklabels(labels, fontsize=7.6)
    ax.set_xlabel("Permutation AUROC Drop (Importance)")
    ax.set_title("(a) Top-10 Failure Predictor Features")
    # Compact group legend
    from matplotlib.patches import Patch
    grp_labels = {
        "stability_conditioning": "Stability & Fisher",
        "ransac_consensus": "RANSAC Consensus",
        "geometric_priors": "Geom. Priors",
        "scene_structure": "Scene Structure",
        "line_stats": "Line Stats",
    }
    handles = [Patch(facecolor=GROUP_COLORS[g], label=grp_labels[g]) for g in grp_labels]
    ax.legend(handles=handles, loc="lower right", fontsize=6.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel (b): Cross-Dataset Zero-Shot Risk-Coverage Transfer
    ax = axes[1]
    cross_list = gate_data.get("cross_dataset", [])
    cross_colors = [PAL["red"], PAL["blue"], PAL["green"], PAL["purple"]]
    c_idx = 0
    for cr in cross_list:
        src, tgt = cr["source"], cr["target"]
        zs = cr["zero_shot"]
        cov = np.array(zs["rc_coverages"]) * 100.0
        mr = np.array(zs["rc_mean_risks"])
        # Normalize risk by full-coverage risk (1.0 at 100% coverage) so all cross-dataset targets compare cleanly on one axis!
        norm_r = mr / max(mr[-1], 1e-6)
        pretty = {"megadepth2k": "MegaDepth", "lamar2k": "LaMAR", "york_urban": "YorkUrban"}
        ax.plot(
            cov,
            norm_r,
            color=cross_colors[c_idx % len(cross_colors)],
            lw=2.1,
            ls=("-" if tgt != "york_urban" else "--"),
            label=f"{pretty.get(src, src)}→{pretty.get(tgt, tgt)} (AUROC={zs['auroc']:.3f})",
        )
        c_idx += 1
    ax.axhline(1.0, color="#888888", ls=":", lw=1.1, label="Unfiltered Classical (1.0x)")
    ax.axvline(80.0, color=PAL["navy"], ls=":", lw=1.0, alpha=0.6)
    ax.set_xlabel("Coverage (%)")
    ax.set_ylabel("Relative Selective Horizon Risk (Normalized)")
    ax.set_title("(b) Zero-Shot Cross-Dataset Transfer")
    ax.set_xlim(20, 101)
    ax.set_ylim(0.0, 1.12)
    ax.legend(loc="lower right", fontsize=7.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel (c): Conformal Selective Risk Control (Finite-Sample Safety Guarantees)
    ax = axes[2]
    conf_df = pd.read_csv(RESULTS / f"conformal_risk_{ds_primary}.csv")
    alphas = conf_df["target_alpha"].to_numpy() * 100.0
    emp_risk = conf_df["test_empirical_risk"].to_numpy() * 100.0
    covs = conf_df["test_coverage"].to_numpy() * 100.0

    x = np.arange(len(alphas))
    bars = ax.bar(x, emp_risk, width=0.52, color=PAL["blue"], edgecolor="white", label="Empirical Test Failure Rate")
    ax.plot(x, alphas, "--o", color=PAL["red"], lw=2.0, ms=6.0, label="Target Risk Budget $\\alpha$ (95% Conf.)")

    for b, er, cv in zip(bars, emp_risk, covs):
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            er + 0.6,
            f"{er:.1f}%\n(cov={cv:.0f}%)",
            ha="center",
            va="bottom",
            fontsize=7.1,
            fontweight="bold",
            color=PAL["navy"],
        )

    ax.set_xticks(x)
    ax.set_xticklabels([f"$\\alpha={a:.0f}\\%$" for a in alphas])
    ax.set_xlabel("User-Specified Risk Tolerance $\\alpha$")
    ax.set_ylabel("Selective Failure Rate on Held-Out Test (%)")
    ax.set_title("(c) Conformal Selective Risk Control (LTT)")
    ax.set_ylim(0, max(alphas) * 1.28)
    ax.legend(loc="upper left", fontsize=7.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    save_fig(fig, "fig5_ablations_cross_conformal")


def fig0_pipeline_overview() -> None:
    """Publication-quality vector architecture diagram of the end-to-end gated AR pipeline."""
    fig, ax = plt.subplots(figsize=(11.4, 3.65))
    ax.set_xlim(0, 11.4)
    ax.set_ylim(0, 3.65)
    ax.axis("off")

    def draw_box(x, y, w, h, title, body, fc, ec, title_color=None, lw=1.4, fontsize_t=8.6, fontsize_b=7.4):
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.04,rounding_size=0.10",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2,
        )
        ax.add_patch(box)
        tc = title_color if title_color else ec
        ax.text(x + w / 2.0, y + h - 0.24, title, ha="center", va="top",
                fontsize=fontsize_t, fontweight="bold", color=tc, zorder=3)
        if body:
            ax.text(x + w / 2.0, y + (h - 0.34) / 2.0, body, ha="center", va="center",
                    fontsize=fontsize_b, color="#1F2937", linespacing=1.28, zorder=3)

    def draw_arrow(x1, y1, x2, y2, color="#475569", lw=1.4, style="-|>", rad=0.0, label=None, lx=0, ly=0, lcolor=None):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(
                arrowstyle=style, color=color, lw=lw,
                connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0,
            ),
            zorder=4,
        )
        if label:
            ax.text(lx, ly, label, ha="center", va="center", fontsize=7.3,
                    fontweight="bold", color=lcolor or color,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9), zorder=5)

    # Background group bands
    band1 = FancyBboxPatch((1.58, 0.22), 2.58, 3.22, boxstyle="round,pad=0.04,rounding_size=0.12",
                           facecolor="#F0F6FB", edgecolor="#B8D4EA", linewidth=1.0, linestyle="--", zorder=1)
    band2 = FancyBboxPatch((4.40, 0.22), 3.32, 3.22, boxstyle="round,pad=0.04,rounding_size=0.12",
                           facecolor="#FFF7F2", edgecolor="#F0C0A8", linewidth=1.0, linestyle="--", zorder=1)
    band3 = FancyBboxPatch((7.96, 0.22), 3.30, 3.22, boxstyle="round,pad=0.04,rounding_size=0.12",
                           facecolor="#F1FAF6", edgecolor="#A8DFC9", linewidth=1.0, linestyle="--", zorder=1)
    for b in (band1, band2, band3):
        ax.add_patch(b)

    ax.text(2.87, 3.30, "Stage 1: Classical VP (18.3 ms CPU)", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color=PAL["blue"], zorder=3)
    ax.text(6.06, 3.30, "Stage 2: White-Box Failure Gate (<1.2 ms)", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color=PAL["red"], zorder=3)
    ax.text(9.61, 3.30, "Stage 3: Selective AR Gating", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color=PAL["green"], zorder=3)

    # Input block
    draw_box(
        0.10, 1.12, 1.26, 1.40,
        "Input Frame",
        "RGB Image $I$\n($\\max\\,640$ px)\n+ Intrinsics $K$\n(AR API / Prior)",
        fc="#F8FAFC", ec=PAL["navy"], title_color=PAL["navy"],
    )

    # Stage 1 blocks (Classical V3)
    draw_box(
        1.73, 1.98, 2.28, 1.08,
        "Canny + HoughP",
        "Adaptive edges ($\\sigma{=}0.33$)\nSegments & normals $\\mathbf{n}_i$\nEdge/coherence maps",
        fc="white", ec=PAL["blue"],
    )
    draw_box(
        1.73, 0.42, 2.28, 1.25,
        "V3: SO(3) MSAC + IRLS",
        "Length-weighted 3-line\n$SO(3)$ RANSAC + $\\mathfrak{so}(3)$ IRLS\n$\\rightarrow\\,\\hat{\\mathbf{u}},\\,\\hat{\\mathbf{l}}_h$, Fisher $H$, $5{\\times}$ Boot",
        fc="white", ec=PAL["blue"],
    )

    # Stage 2 blocks (45 Features + Calibrated Gate)
    draw_box(
        4.54, 1.92, 3.04, 1.14,
        "45 Zero-NN Diagnostic Cues",
        "Line stats (11) · RANSAC consensus (14)\nFisher $H$ & $5{\\times}$ bootstrap spread (9)\nScene structure (7) · Geom. priors (4)",
        fc="white", ec=PAL["amber"], title_color="#B45309",
    )
    draw_box(
        4.54, 0.42, 3.04, 1.18,
        "Calibrated Ensemble + LTT",
        "Soft-vote (LR + RF + HistGBM)\nPost-hoc Platt calibration $\\rightarrow\\,\\hat{p}_{\\mathrm{fail}}\\in[0,1]$\nConformal LTT threshold $\\theta^*(\\alpha,\\,\\delta)$",
        fc="white", ec=PAL["red"],
    )

    # Decision diamond
    cx, cy = 8.52, 1.82
    dx, dy = 0.50, 0.48
    diamond = Polygon(
        [(cx, cy + dy), (cx + dx, cy), (cx, cy - dy), (cx - dx, cy)],
        closed=True, facecolor="#FFFBEB", edgecolor=PAL["navy"], linewidth=1.5, zorder=3,
    )
    ax.add_patch(diamond)
    ax.text(cx, cy, "$\\hat{p}_{\\mathrm{fail}} \\leq \\theta^*$?", ha="center", va="center",
            fontsize=7.5, fontweight="bold", color=PAL["navy"], zorder=4)

    # Stage 3 outputs (Trust vs Reject)
    draw_box(
        9.22, 2.02, 1.94, 1.04,
        "TRUST (~80% Frames)",
        "Output Classical V3 ($\\hat{\\mathbf{u}},\\,\\hat{\\mathbf{l}}_h$)\nSkip neural network\nLatency: 18.3 ms CPU",
        fc="#E6F7F1", ec=PAL["green"], title_color="#047857",
    )
    draw_box(
        9.22, 0.42, 1.94, 1.24,
        "REJECT (~20% Frames)",
        "Mode A: Safe AR Abstain\nMode B: GeoCalib Fallback\n(382 ms MPS / 1.76 s CPU)",
        fc="#FEF2EE", ec=PAL["red"], title_color="#B91C1C",
    )

    # Arrows
    draw_arrow(1.36, 2.25, 1.73, 2.50, color=PAL["navy"])
    draw_arrow(2.87, 1.98, 2.87, 1.67, color=PAL["blue"])
    draw_arrow(4.01, 2.52, 4.54, 2.52, color=PAL["blue"])
    draw_arrow(4.01, 1.05, 4.54, 2.15, color=PAL["blue"])
    draw_arrow(6.06, 1.92, 6.06, 1.60, color=PAL["red"])
    draw_arrow(7.58, 1.01, 8.22, 1.54, color=PAL["red"])
    draw_arrow(8.84, 2.06, 9.22, 2.48, color=PAL["green"], label="Yes", lx=8.98, ly=2.48, lcolor="#047857")
    draw_arrow(8.84, 1.58, 9.22, 1.12, color=PAL["red"], label="No", lx=8.98, ly=1.18, lcolor="#B91C1C")

    plt.tight_layout(pad=0.2)
    save_fig(fig, "fig0_pipeline_overview")


def main() -> int:
    setup_style()
    gate_path = RESULTS / "gate_evaluation_full.json"
    if not gate_path.exists():
        raise FileNotFoundError(f"Missing {gate_path}; run train_and_evaluate_gate.py first.")
    with open(gate_path, "r") as f:
        gate_data = json.load(f)

    print("Generating publication figures...")
    fig0_pipeline_overview()
    fig1_research_gap()
    fig2_ransac_ablations()
    fig3_calibration_reliability(gate_data)
    fig4_risk_coverage_pareto(gate_data)
    fig5_ablations_cross_conformal(gate_data)
    print(f"[DONE] All figures written to {FIGURES}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
