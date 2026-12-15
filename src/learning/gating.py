"""Person B: Selective prediction (Risk-Coverage / AURC / E-AURC) & Hybrid Gated Fallback analytics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass
class RiskCoverageCurve:
    """Selective abstention risk-coverage curve & summary metrics."""

    name: str
    coverages: np.ndarray         # (M,) in (0, 1]
    mean_risks: np.ndarray        # selective mean error at each coverage
    median_risks: np.ndarray      # selective median error at each coverage
    fail_rates: np.ndarray        # selective failure rate at each coverage
    aurc: float                   # Area Under Risk-Coverage curve (lower is better)
    e_aurc: float                 # Excess AURC over Oracle (lower is better)
    oracle_aurc: float


def compute_risk_coverage(
    name: str,
    risk_scores: np.ndarray,
    errors: np.ndarray,
    y_fail: np.ndarray,
    coverages: np.ndarray | None = None,
) -> RiskCoverageCurve:
    """Compute Risk-Coverage curve where lower `risk_scores` means higher trust (accepted first).

    Uses exact tie-breaking average ordering and computes AURC & E-AURC (Geifman & El-Yaniv,
    NIPS 2017 / Ding et al. selective classification standard).
    """
    scores = np.asarray(risk_scores, dtype=np.float64)
    errs = np.asarray(errors, dtype=np.float64)
    fails = np.asarray(y_fail, dtype=np.float64)
    n = len(errs)

    if coverages is None:
        coverages = np.linspace(0.10, 1.00, 91)

    # Sort ascending by predicted risk (most trusted first)
    # Deterministic small jitter breaks exact ties cleanly without bias
    rng = np.random.default_rng(42)
    order = np.argsort(scores + rng.uniform(-1e-12, 1e-12, size=n))
    sorted_errs = errs[order]
    sorted_fails = fails[order]

    # Oracle ordering: lowest actual error first
    oracle_order = np.argsort(errs)
    oracle_errs = errs[oracle_order]

    # Exact full-resolution AURC across k = 1..n
    cum_mean = np.cumsum(sorted_errs) / np.arange(1, n + 1)
    oracle_cum_mean = np.cumsum(oracle_errs) / np.arange(1, n + 1)
    aurc = float(np.mean(cum_mean))
    oracle_aurc = float(np.mean(oracle_cum_mean))
    e_aurc = float(aurc - oracle_aurc)

    mean_r, med_r, fail_r = [], [], []
    for c in coverages:
        k = max(1, int(round(c * n)))
        mean_r.append(float(np.mean(sorted_errs[:k])))
        med_r.append(float(np.median(sorted_errs[:k])))
        fail_r.append(float(np.mean(sorted_fails[:k])))

    return RiskCoverageCurve(
        name=name,
        coverages=np.asarray(coverages, dtype=np.float64),
        mean_risks=np.asarray(mean_r, dtype=np.float64),
        median_risks=np.asarray(med_r, dtype=np.float64),
        fail_rates=np.asarray(fail_r, dtype=np.float64),
        aurc=aurc,
        e_aurc=e_aurc,
        oracle_aurc=oracle_aurc,
    )


@dataclass
class HybridGatingCurve:
    """Hybrid Classical + Neural Fallback (GeoCalib) Accuracy vs Compute Pareto curve."""

    name: str
    classical_coverages: np.ndarray     # fraction handled by fast classical pipeline
    fallback_rates: np.ndarray          # fraction routed to GeoCalib
    hybrid_mean_err: np.ndarray         # hybrid mean horizon/gravity error
    hybrid_median_err: np.ndarray       # hybrid median error
    hybrid_fail_rate: np.ndarray        # hybrid failure rate (> tau)
    hybrid_auc: np.ndarray              # hybrid AUC@0.25 (or @5 deg)
    avg_latency_ms: np.ndarray          # expected per-image latency (ms)
    compute_ratio_vs_deep: np.ndarray   # avg_latency / deep_latency
    speedup_vs_deep: np.ndarray         # deep_latency / avg_latency


def compute_hybrid_gating_curve(
    name: str,
    risk_scores: np.ndarray,
    classical_err: np.ndarray,
    deep_err: np.ndarray,
    classical_ms: np.ndarray,
    deep_ms: np.ndarray,
    gate_overhead_ms: float = 0.3,
    fail_thresh: float = 0.05,
    auc_max_thresh: float = 0.25,
    coverages: np.ndarray | None = None,
) -> HybridGatingCurve:
    """Evaluate Hybrid Gated System across classical coverage c in [0, 1].

    For each target classical coverage c:
      - The lowest-risk c*N frames use the classical estimate (cost = classical_ms + gate_overhead_ms).
      - The remaining (1-c)*N high-risk frames fall back to GeoCalib
        (cost = classical_ms + gate_overhead_ms + deep_ms).
      - At c = 0.0, 100% of frames go straight to GeoCalib (cost = deep_ms).
      - At c = 1.0, 100% of frames use Classical only (cost = classical_ms).
    """
    from ..classical.geometry import compute_auc

    scores = np.asarray(risk_scores, dtype=np.float64)
    c_err = np.asarray(classical_err, dtype=np.float64)
    d_err = np.asarray(deep_err, dtype=np.float64)
    c_ms = np.asarray(classical_ms, dtype=np.float64)
    d_ms = np.asarray(deep_ms, dtype=np.float64)
    n = len(c_err)

    if coverages is None:
        coverages = np.linspace(0.0, 1.0, 41)

    rng = np.random.default_rng(42)
    order = np.argsort(scores + rng.uniform(-1e-12, 1e-12, size=n))
    mean_deep_ms = float(np.mean(d_ms))

    h_mean, h_med, h_fail, h_auc, h_lat, c_ratio, spd = [], [], [], [], [], [], []
    for c in coverages:
        k = int(round(c * n))
        accepted = np.zeros(n, dtype=bool)
        if k > 0:
            accepted[order[:k]] = True

        errs = np.where(accepted, c_err, d_err)
        if k == 0:
            lats = d_ms
        elif k == n:
            lats = c_ms
        else:
            lats = np.where(accepted, c_ms + gate_overhead_ms, c_ms + gate_overhead_ms + d_ms)

        avg_lat = float(np.mean(lats))
        h_mean.append(float(np.mean(errs)))
        h_med.append(float(np.median(errs)))
        h_fail.append(float(np.mean(errs > fail_thresh)))
        h_auc.append(float(compute_auc(errs, auc_max_thresh)))
        h_lat.append(avg_lat)
        c_ratio.append(avg_lat / max(mean_deep_ms, 1e-6))
        spd.append(mean_deep_ms / max(avg_lat, 1e-6))

    cov_arr = np.asarray(coverages, dtype=np.float64)
    return HybridGatingCurve(
        name=name,
        classical_coverages=cov_arr,
        fallback_rates=1.0 - cov_arr,
        hybrid_mean_err=np.asarray(h_mean),
        hybrid_median_err=np.asarray(h_med),
        hybrid_fail_rate=np.asarray(h_fail),
        hybrid_auc=np.asarray(h_auc),
        avg_latency_ms=np.asarray(h_lat),
        compute_ratio_vs_deep=np.asarray(c_ratio),
        speedup_vs_deep=np.asarray(spd),
    )


def summarize_operating_point(
    curve: HybridGatingCurve,
    classical_mean_err: float,
    deep_mean_err: float,
    target_cov: float = 0.80,
) -> Dict[str, float]:
    """Extract the exact measurable headline claim metrics at a given classical coverage (e.g., 80%)."""
    idx = int(np.argmin(np.abs(curve.classical_coverages - target_cov)))
    h_err = float(curve.hybrid_mean_err[idx])
    err_reduction_pct = 100.0 * (classical_mean_err - h_err) / max(classical_mean_err, 1e-9)
    total_gap = max(classical_mean_err - deep_mean_err, 1e-9)
    gap_recovered_pct = 100.0 * (classical_mean_err - h_err) / total_gap
    return {
        "coverage": float(curve.classical_coverages[idx]),
        "fallback_rate": float(curve.fallback_rates[idx]),
        "hybrid_mean_err": h_err,
        "hybrid_median_err": float(curve.hybrid_median_err[idx]),
        "hybrid_fail_rate": float(curve.hybrid_fail_rate[idx]),
        "hybrid_auc": float(curve.hybrid_auc[idx]),
        "error_reduction_vs_classical_pct": err_reduction_pct,
        "deep_gap_recovered_pct": gap_recovered_pct,
        "avg_latency_ms": float(curve.avg_latency_ms[idx]),
        "compute_pct_of_deep": 100.0 * float(curve.compute_ratio_vs_deep[idx]),
        "speedup_vs_deep": float(curve.speedup_vs_deep[idx]),
    }
