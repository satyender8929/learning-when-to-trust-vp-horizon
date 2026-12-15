"""Person B: Domain-informed geometric, consensus, stability, and structural feature extraction.

Extracts 42 zero-NN, ultra-fast (<2 ms) diagnostic features grouped into 5 ablative families:
  1. line_stats             (11): segment count, normalized length distribution, orientation entropy, spatial coverage
  2. ransac_consensus       (12): MSAC score, inlier ratios, per-VP support balance, residuals, ambiguity margin
  3. stability_conditioning  (9): multi-restart bootstrap zenith/horizon dispersion, so(3) Fisher Hessian, VP normal conds
  4. scene_structure         (6): adaptive Canny edge density (total/top/bottom/ratio), structure tensor coherence, sharpness
  5. geometric_priors        (4): predicted |roll|, |pitch|, normalized horizon center height, horizon slope
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from ..classical.line_detector import LineDetectionResult
from ..classical.ransac_vp import ClassicalEstimate


FEATURE_GROUPS: Dict[str, List[str]] = {
    "line_stats": [
        "n_segments",
        "log_n_segments",
        "n_long_005",
        "n_long_010",
        "n_long_015",
        "sum_len_norm",
        "mean_len_norm",
        "p90_len_norm",
        "max_len_norm",
        "orient_entropy",
        "spatial_grid_coverage",
    ],
    "ransac_consensus": [
        "msac_score_norm",
        "inlier_count_total",
        "inlier_ratio_count",
        "inlier_ratio_length",
        "vert_inlier_count",
        "vert_inlier_len_ratio",
        "horiz_max_inlier_count",
        "horiz_min_inlier_count",
        "horiz_len_ratio",
        "second_vp_support_ratio",
        "score_margin_ratio",
        "residual_median_deg",
        "residual_iqr_deg",
        "residual_p90_deg",
    ],
    "stability_conditioning": [
        "boot_up_spread_mean_deg",
        "boot_up_spread_max_deg",
        "boot_up_spread_std_deg",
        "boot_hor_spread",
        "log_fisher_eig_min",
        "log_fisher_eig_max",
        "log_fisher_cond",
        "log_vp_cond_vert",
        "log_vp_cond_horiz_min",
    ],
    "scene_structure": [
        "edge_density_total",
        "edge_density_top",
        "edge_density_bottom",
        "edge_density_top_bottom_ratio",
        "coherence_mean",
        "coherence_std",
        "laplacian_sharpness",
    ],
    "geometric_priors": [
        "abs_roll_pred_deg",
        "abs_pitch_pred_deg",
        "horizon_y_center_norm",
        "horizon_abs_slope",
    ],
}

ALL_FEATURE_NAMES: List[str] = [
    feat for group in FEATURE_GROUPS.values() for feat in group
]


def _orientation_entropy(angles_rad: np.ndarray, lengths: np.ndarray, n_bins: int = 18) -> float:
    """Length-weighted Shannon entropy of segment orientations in [0, pi), normalized to [0, 1].

    Structured architectural scenes concentrate mass in 2-3 sharp peaks (low entropy);
    foliage, trees, and rocks scatter uniformly across all angles (entropy -> 1.0).
    """
    if len(angles_rad) == 0:
        return 1.0
    hist, _ = np.histogram(angles_rad, bins=n_bins, range=(0.0, np.pi), weights=lengths)
    total = float(np.sum(hist))
    if total <= 1e-12:
        return 1.0
    p = hist / total
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)) / np.log(n_bins))


def _spatial_grid_coverage(segments: np.ndarray, width: int, height: int, grid: int = 4) -> float:
    """Fraction of grid x grid spatial cells containing at least one segment midpoint."""
    if len(segments) == 0:
        return 0.0
    mx = 0.5 * (segments[:, 0] + segments[:, 2])
    my = 0.5 * (segments[:, 1] + segments[:, 3])
    gx = np.clip((mx / max(width, 1) * grid).astype(int), 0, grid - 1)
    gy = np.clip((my / max(height, 1) * grid).astype(int), 0, grid - 1)
    occupied = len(set(zip(gx.tolist(), gy.tolist())))
    return float(occupied) / float(grid * grid)


def extract_features(det: LineDetectionResult, est: ClassicalEstimate) -> Dict[str, float]:
    """Extract the full dictionary of 45 fast geometric/structural/stability features."""
    diag = float(np.hypot(det.work_width, det.work_height))
    n_seg = len(det.segments)
    lens = det.lengths
    lens_norm = lens / max(diag, 1e-6)
    sum_len = float(np.sum(lens))
    sum_len_norm = float(np.sum(lens_norm))

    # 1. Line statistics
    if n_seg > 0:
        n_long_005 = float(np.sum(lens_norm >= 0.05))
        n_long_010 = float(np.sum(lens_norm >= 0.10))
        n_long_015 = float(np.sum(lens_norm >= 0.15))
        mean_len_norm = float(np.mean(lens_norm))
        p90_len_norm = float(np.percentile(lens_norm, 90))
        max_len_norm = float(np.max(lens_norm))
    else:
        n_long_005 = n_long_010 = n_long_015 = 0.0
        mean_len_norm = p90_len_norm = max_len_norm = 0.0

    orient_ent = _orientation_entropy(det.angles_rad, lens)
    spatial_cov = _spatial_grid_coverage(det.segments, det.work_width, det.work_height)

    # 2. RANSAC consensus & VP balance
    inlier_cnt_total = float(est.inlier_count_total)
    inlier_ratio_cnt = inlier_cnt_total / max(float(n_seg), 1.0)
    inlier_len_total = float(np.sum(est.inlier_length_per_vp))
    inlier_ratio_len = inlier_len_total / max(sum_len, 1e-6)
    msac_score_norm = float(est.best_score) / max(sum_len, 1e-6)

    c_v = float(est.inlier_counts_per_vp[0])
    c_h1 = float(est.inlier_counts_per_vp[1])
    c_h2 = float(est.inlier_counts_per_vp[2])
    horiz_max_cnt = max(c_h1, c_h2)
    horiz_min_cnt = min(c_h1, c_h2)

    l_v = float(est.inlier_length_per_vp[0])
    l_h1 = float(est.inlier_length_per_vp[1])
    l_h2 = float(est.inlier_length_per_vp[2])
    vert_len_ratio = l_v / max(sum_len, 1e-6)
    horiz_len_ratio = (l_h1 + l_h2) / max(sum_len, 1e-6)

    # Second-largest VP length support fraction (critical: 1 VP alone cannot uniquely constrain 3D orientation!)
    sorted_vp_lens = np.sort(est.inlier_length_per_vp)[::-1]
    second_vp_support = float(sorted_vp_lens[1]) / max(sum_len, 1e-6)

    # Ambiguity margin between #1 consensus hypothesis and #2 distinct hypothesis
    score_margin = float(
        np.clip((est.best_score - est.second_best_score) / max(est.best_score, 1e-6), 0.0, 1.0)
    )

    if len(est.inlier_residuals_deg) >= 3:
        res_med = float(np.median(est.inlier_residuals_deg))
        res_iqr = float(
            np.percentile(est.inlier_residuals_deg, 75)
            - np.percentile(est.inlier_residuals_deg, 25)
        )
        res_p90 = float(np.percentile(est.inlier_residuals_deg, 90))
    else:
        res_med, res_iqr, res_p90 = 5.0, 5.0, 10.0

    # 3. Bootstrap stability & Fisher / normal-matrix conditioning
    fe = np.sort(np.maximum(est.fisher_eigenvalues, 0.0))[::-1]  # fe[0] >= fe[1] >= fe[2]
    log_fe_min = float(np.log1p(fe[2]))
    log_fe_max = float(np.log1p(fe[0]))
    log_fe_cond = float(np.log1p(min(1e6, fe[0] / max(fe[2], 1e-6))))

    log_vp_cond_v = float(np.log1p(est.vp_normal_conds[0]))
    log_vp_cond_hmin = float(np.log1p(min(est.vp_normal_conds[1], est.vp_normal_conds[2])))

    # 4. Scene structure (zero-NN OpenCV diagnostics)
    top_bot_ratio = float(det.edge_density_top / max(det.edge_density_bottom, 1e-4))
    top_bot_ratio = float(np.clip(top_bot_ratio, 0.0, 10.0))

    # 5. Geometric plausibility priors
    abs_roll = float(abs(est.roll_pred_deg))
    abs_pitch = float(abs(est.pitch_pred_deg))
    if np.isfinite(est.horizon_y_left) and np.isfinite(est.horizon_y_right):
        hy_center = float(
            np.clip(0.5 * (est.horizon_y_left + est.horizon_y_right) / max(det.work_height, 1), -2.0, 3.0)
        )
        h_slope = float(
            np.clip(abs(est.horizon_y_right - est.horizon_y_left) / max(det.work_width, 1), 0.0, 5.0)
        )
    else:
        hy_center = 3.0
        h_slope = 5.0

    return {
        # line_stats
        "n_segments": float(n_seg),
        "log_n_segments": float(np.log1p(n_seg)),
        "n_long_005": n_long_005,
        "n_long_010": n_long_010,
        "n_long_015": n_long_015,
        "sum_len_norm": sum_len_norm,
        "mean_len_norm": mean_len_norm,
        "p90_len_norm": p90_len_norm,
        "max_len_norm": max_len_norm,
        "orient_entropy": orient_ent,
        "spatial_grid_coverage": spatial_cov,
        # ransac_consensus
        "msac_score_norm": msac_score_norm,
        "inlier_count_total": inlier_cnt_total,
        "inlier_ratio_count": inlier_ratio_cnt,
        "inlier_ratio_length": inlier_ratio_len,
        "vert_inlier_count": c_v,
        "vert_inlier_len_ratio": vert_len_ratio,
        "horiz_max_inlier_count": horiz_max_cnt,
        "horiz_min_inlier_count": horiz_min_cnt,
        "horiz_len_ratio": horiz_len_ratio,
        "second_vp_support_ratio": second_vp_support,
        "score_margin_ratio": score_margin,
        "residual_median_deg": res_med,
        "residual_iqr_deg": res_iqr,
        "residual_p90_deg": res_p90,
        # stability_conditioning
        "boot_up_spread_mean_deg": float(est.bootstrap_up_spread_mean_deg),
        "boot_up_spread_max_deg": float(est.bootstrap_up_spread_max_deg),
        "boot_up_spread_std_deg": float(est.bootstrap_up_spread_std_deg),
        "boot_hor_spread": float(min(est.bootstrap_hor_spread, 5.0)),
        "log_fisher_eig_min": log_fe_min,
        "log_fisher_eig_max": log_fe_max,
        "log_fisher_cond": log_fe_cond,
        "log_vp_cond_vert": log_vp_cond_v,
        "log_vp_cond_horiz_min": log_vp_cond_hmin,
        # scene_structure
        "edge_density_total": float(det.edge_density_total),
        "edge_density_top": float(det.edge_density_top),
        "edge_density_bottom": float(det.edge_density_bottom),
        "edge_density_top_bottom_ratio": top_bot_ratio,
        "coherence_mean": float(det.coherence_mean),
        "coherence_std": float(det.coherence_std),
        "laplacian_sharpness": float(det.laplacian_sharpness),
        # geometric_priors
        "abs_roll_pred_deg": abs_roll,
        "abs_pitch_pred_deg": abs_pitch,
        "horizon_y_center_norm": hy_center,
        "horizon_abs_slope": h_slope,
    }


def get_feature_columns(groups: List[str] | None = None) -> List[str]:
    """Return ordered list of feature column names for selected feature groups."""
    if groups is None:
        return list(ALL_FEATURE_NAMES)
    cols: List[str] = []
    for g in groups:
        cols.extend(FEATURE_GROUPS[g])
    return cols
