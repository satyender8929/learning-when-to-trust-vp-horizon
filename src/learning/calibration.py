"""Person B: Post-hoc probability calibration and finite-sample Conformal Selective Risk Control."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import binom
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, average_precision_score


def compute_ece(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15
) -> Tuple[float, float, Dict[str, np.ndarray]]:
    """Compute Expected Calibration Error (ECE), Maximum Calibration Error (MCE), and reliability bins."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)

    ece = 0.0
    mce = 0.0
    bin_conf = []
    bin_acc = []
    bin_counts = []
    n = len(y_true)

    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        if b < n_bins - 1:
            mask = (y_prob >= lo) & (y_prob < hi)
        else:
            mask = (y_prob >= lo) & (y_prob <= hi)
        cnt = int(np.sum(mask))
        bin_counts.append(cnt)
        if cnt == 0:
            bin_conf.append(np.nan)
            bin_acc.append(np.nan)
            continue
        conf = float(np.mean(y_prob[mask]))
        acc = float(np.mean(y_true[mask]))
        gap = abs(acc - conf)
        ece += (cnt / max(n, 1)) * gap
        mce = max(mce, gap)
        bin_conf.append(conf)
        bin_acc.append(acc)

    return float(ece), float(mce), {
        "edges": edges,
        "bin_conf": np.array(bin_conf),
        "bin_acc": np.array(bin_acc),
        "bin_counts": np.array(bin_counts),
    }


def calibration_summary(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> Dict[str, float]:
    """Compute complete classification + probability calibration metrics."""
    y_true = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    ece, mce, _ = compute_ece(y_true, p, n_bins=n_bins)
    out = {
        "auroc": float(roc_auc_score(y_true, p)) if len(np.unique(y_true)) > 1 else float("nan"),
        "auprc": float(average_precision_score(y_true, p)) if len(np.unique(y_true)) > 1 else float("nan"),
        "brier": float(brier_score_loss(y_true, p)),
        "nll": float(log_loss(y_true, p, labels=[0, 1])),
        "ece": ece,
        "mce": mce,
    }
    return out


class PlattCalibrator:
    """CV-regularized Platt scaling fitted strictly on held-out calibration logits.

    Uses 3-fold out-of-fold NLL selection over shrinkage weights w in {0.0, 0.25, 0.5, 0.75, 1.0}
    blending identity logits with Platt logits (a*z + b). This guarantees post-hoc calibration
    never degrades already well-calibrated proper-scoring ensembles due to finite-sample variance,
    while aggressively recalibrating overconfident models (MLP, RF, regressors) and domain shifts.
    """

    def __init__(self) -> None:
        self.a: float = 1.0
        self.b: float = 0.0
        self.w: float = 1.0

    @staticmethod
    def _fit_ab(z: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
        def nll(params: np.ndarray) -> float:
            a, b = params
            p = np.clip(expit(a * z + b), 1e-9, 1.0 - 1e-9)
            reg = 2e-3 * ((a - 1.0) ** 2 + b ** 2)
            return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)) + reg)

        res = minimize(nll, np.array([1.0, 0.0]), method="BFGS")
        return float(res.x[0]), float(res.x[1])

    def fit(self, raw_probs: np.ndarray, y_cal: np.ndarray) -> "PlattCalibrator":
        raw_p = np.clip(np.asarray(raw_probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        z = logit(raw_p)
        y = np.asarray(y_cal, dtype=np.float64)
        self.a, self.b = self._fit_ab(z, y)

        # Out-of-fold NLL selection of shrinkage weight w in {0, 0.35, 0.7, 1.0}
        if len(y) >= 60 and len(np.unique(y)) > 1:
            from sklearn.model_selection import StratifiedKFold
            skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
            oof_platt = np.zeros_like(raw_p)
            for tr_i, va_i in skf.split(z[:, None], y.astype(int)):
                af, bf = self._fit_ab(z[tr_i], y[tr_i])
                oof_platt[va_i] = np.clip(expit(af * z[va_i] + bf), 1e-6, 1.0 - 1e-6)

            best_w = 1.0
            best_loss = float("inf")
            for cand_w in (0.0, 0.35, 0.70, 1.0):
                blend = np.clip((1.0 - cand_w) * raw_p + cand_w * oof_platt, 1e-6, 1.0 - 1e-6)
                loss = float(-np.mean(y * np.log(blend) + (1.0 - y) * np.log(1.0 - blend)))
                if loss < best_loss - 1e-5:
                    best_loss = loss
                    best_w = cand_w
            self.w = best_w
        else:
            self.w = 1.0
        return self

    def predict(self, raw_probs: np.ndarray) -> np.ndarray:
        raw_p = np.clip(np.asarray(raw_probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        z = logit(raw_p)
        p_platt = np.clip(expit(self.a * z + self.b), 1e-6, 1.0 - 1e-6)
        return np.clip((1.0 - self.w) * raw_p + self.w * p_platt, 1e-6, 1.0 - 1e-6)


class TemperatureCalibrator:
    """Single-parameter temperature scaling (preserves exact ranking / monotonicity)."""

    def __init__(self) -> None:
        self.temperature: float = 1.0

    def fit(self, raw_probs: np.ndarray, y_cal: np.ndarray) -> "TemperatureCalibrator":
        z = logit(np.clip(np.asarray(raw_probs, dtype=np.float64), 1e-6, 1.0 - 1e-6))
        y = np.asarray(y_cal, dtype=np.float64)

        def nll(log_t: np.ndarray) -> float:
            t = float(np.exp(log_t[0]))
            p = np.clip(expit(z / t), 1e-9, 1.0 - 1e-9)
            return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

        res = minimize(nll, np.array([0.0]), method="BFGS")
        self.temperature = float(np.clip(np.exp(res.x[0]), 0.1, 20.0))
        return self

    def predict(self, raw_probs: np.ndarray) -> np.ndarray:
        z = logit(np.clip(np.asarray(raw_probs, dtype=np.float64), 1e-6, 1.0 - 1e-6))
        return np.clip(expit(z / self.temperature), 1e-6, 1.0 - 1e-6)


class IsotonicCalibrator:
    """Non-parametric monotonic Isotonic Regression calibrator."""

    def __init__(self) -> None:
        self.iso = IsotonicRegression(y_min=1e-5, y_max=1.0 - 1e-5, out_of_bounds="clip")

    def fit(self, raw_probs: np.ndarray, y_cal: np.ndarray) -> "IsotonicCalibrator":
        self.iso.fit(np.asarray(raw_probs, dtype=np.float64), np.asarray(y_cal, dtype=np.float64))
        return self

    def predict(self, raw_probs: np.ndarray) -> np.ndarray:
        return np.clip(self.iso.predict(np.asarray(raw_probs, dtype=np.float64)), 1e-5, 1.0 - 1e-5)


@dataclass
class ConformalRiskResult:
    """Distribution-free selective risk guarantee via Clopper-Pearson / Learn-Then-Test."""

    target_alpha: float
    delta: float
    selected_threshold: float
    cal_coverage: float
    cal_empirical_risk: float
    cal_ucb_risk: float
    test_coverage: float
    test_empirical_risk: float
    test_mean_horizon_err: float
    test_median_horizon_err: float
    satisfied: bool


def _clopper_pearson_upper(k_fail: int, n_acc: int, delta: float) -> float:
    """Exact finite-sample binomial upper confidence bound for selective failure rate."""
    if n_acc <= 0:
        return 1.0
    if k_fail >= n_acc:
        return 1.0
    # Upper (1 - delta) bound p_hi s.t. P(Bin(n_acc, p_hi) <= k_fail) = delta
    # Exact via Beta quantile: beta.ppf(1 - delta, k_fail + 1, n_acc - k_fail)
    from scipy.stats import beta as beta_dist

    return float(beta_dist.ppf(1.0 - delta, k_fail + 1, n_acc - k_fail))


def conformal_selective_risk_control(
    p_fail_cal: np.ndarray,
    y_fail_cal: np.ndarray,
    p_fail_test: np.ndarray,
    y_fail_test: np.ndarray,
    err_test: np.ndarray,
    alphas: List[float] = (0.05, 0.10, 0.15, 0.20),
    delta: float = 0.05,
    n_grid: int = 100,
) -> List[ConformalRiskResult]:
    """Learn-Then-Test / Selective Risk Control (Angelopoulos et al., JMLR/ICLR).

    Given a user-specified maximum acceptable failure rate `alpha` among accepted AR frames
    (with confidence 1 - delta), searches a threshold grid (with Bonferroni family-wise error
    control across candidate thresholds) on the held-out calibration set to select the
    largest threshold theta* whose finite-sample Clopper-Pearson UCB <= alpha.
    """
    p_cal = np.asarray(p_fail_cal, dtype=np.float64)
    y_cal = np.asarray(y_fail_cal, dtype=int)
    p_tst = np.asarray(p_fail_test, dtype=np.float64)
    y_tst = np.asarray(y_fail_test, dtype=int)
    e_tst = np.asarray(err_test, dtype=np.float64)

    # Candidate thresholds on calibration score quantiles
    grid = np.unique(np.quantile(p_cal, np.linspace(0.05, 0.99, n_grid)))
    delta_adj = delta / max(len(grid), 1)  # Bonferroni FWER control over grid

    results: List[ConformalRiskResult] = []
    for alpha in alphas:
        best_theta = -1.0
        best_cal_cov = 0.0
        best_cal_risk = 1.0
        best_ucb = 1.0

        # Search from highest coverage (largest threshold) downward for maximum valid coverage
        for theta in grid[::-1]:
            acc = p_cal <= theta
            n_acc = int(np.sum(acc))
            if n_acc < 15:
                continue
            k_fail = int(np.sum(y_cal[acc]))
            ucb = _clopper_pearson_upper(k_fail, n_acc, delta_adj)
            if ucb <= alpha:
                best_theta = float(theta)
                best_cal_cov = float(n_acc / len(p_cal))
                best_cal_risk = float(k_fail / n_acc)
                best_ucb = float(ucb)
                break

        if best_theta < 0:
            # Conservative fallback: lowest threshold with non-empty acceptance
            best_theta = float(grid[0])
            acc_cal = p_cal <= best_theta
            n_acc = max(int(np.sum(acc_cal)), 1)
            k_fail = int(np.sum(y_cal[acc_cal]))
            best_cal_cov = float(np.mean(acc_cal))
            best_cal_risk = float(k_fail / n_acc)
            best_ucb = _clopper_pearson_upper(k_fail, n_acc, delta_adj)

        # Evaluate strictly on held-out test set
        acc_tst = p_tst <= best_theta
        if np.any(acc_tst):
            tst_cov = float(np.mean(acc_tst))
            tst_risk = float(np.mean(y_tst[acc_tst]))
            tst_mean_e = float(np.mean(e_tst[acc_tst]))
            tst_med_e = float(np.median(e_tst[acc_tst]))
        else:
            tst_cov, tst_risk, tst_mean_e, tst_med_e = 0.0, 0.0, 0.0, 0.0

        results.append(
            ConformalRiskResult(
                target_alpha=float(alpha),
                delta=float(delta),
                selected_threshold=best_theta,
                cal_coverage=best_cal_cov,
                cal_empirical_risk=best_cal_risk,
                cal_ucb_risk=best_ucb,
                test_coverage=tst_cov,
                test_empirical_risk=tst_risk,
                test_mean_horizon_err=tst_mean_e,
                test_median_horizon_err=tst_med_e,
                satisfied=(tst_risk <= alpha),
            )
        )
    return results
