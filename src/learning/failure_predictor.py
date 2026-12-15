"""Person B: Calibrated failure prediction models, baselines, feature ablations, and PyTorch MLP."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .calibration import (
    IsotonicCalibrator,
    PlattCalibrator,
    TemperatureCalibrator,
    calibration_summary,
)


class _TorchFailureMLP(nn.Module):
    """Lightweight 2-layer calibrated residual MLP meta-predictor (<0.1 ms inference)."""

    def __init__(self, in_dim: int, hidden: int = 64, dropout: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class TorchMLPWrapper:
    """Scikit-learn compatible wrapper around lightweight PyTorch MLP failure predictor."""

    def __init__(
        self,
        hidden: int = 64,
        epochs: int = 120,
        lr: float = 2e-3,
        weight_decay: float = 1e-3,
        seed: int = 42,
    ) -> None:
        self.hidden = hidden
        self.epochs = epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.seed = seed
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler()
        self.model: Optional[_TorchFailureMLP] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TorchMLPWrapper":
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        Xs = self.scaler.fit_transform(self.imputer.fit_transform(X)).astype(np.float32)
        ys = np.asarray(y, dtype=np.float32)

        self.model = _TorchFailureMLP(Xs.shape[1], hidden=self.hidden)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        pos_rate = float(np.clip(np.mean(ys), 0.05, 0.95))
        pos_weight = torch.tensor([(1.0 - pos_rate) / pos_rate], dtype=torch.float32)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        X_t = torch.from_numpy(Xs)
        y_t = torch.from_numpy(ys)
        n = len(X_t)
        batch_size = min(128, max(32, n // 8))

        self.model.train()
        for _ in range(self.epochs):
            perm = torch.randperm(n)
            for i in range(0, n, batch_size):
                idx = perm[i : i + batch_size]
                opt.zero_grad()
                logits = self.model(X_t[idx])
                loss = loss_fn(logits, y_t[idx])
                loss.backward()
                opt.step()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.model is not None
        Xs = self.scaler.transform(self.imputer.transform(X)).astype(np.float32)
        self.model.eval()
        with torch.no_grad():
            probs = torch.sigmoid(self.model(torch.from_numpy(Xs))).numpy().astype(np.float64)
        return np.stack([1.0 - probs, probs], axis=1)


@dataclass
class FittedFailureModel:
    """Container holding a fitted failure model + its held-out calibrators."""

    name: str
    feature_cols: List[str]
    estimator: Any
    is_regressor: bool
    platt: PlattCalibrator
    temp: TemperatureCalibrator
    isotonic: IsotonicCalibrator

    def predict_raw(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self.feature_cols].to_numpy(dtype=np.float64)
        if self.is_regressor:
            # Map predicted log-error to (0, 1) monotonic score for calibration
            raw = self.estimator.predict(X)
            return np.clip(1.0 / (1.0 + np.exp(-(raw - np.median(raw)) * 5.0)), 1e-5, 1.0 - 1e-5)
        return np.clip(self.estimator.predict_proba(X)[:, 1], 1e-6, 1.0 - 1e-6)

    def predict_calibrated(self, df: pd.DataFrame, method: str = "platt") -> np.ndarray:
        raw = self.predict_raw(df)
        if method == "raw":
            return raw
        if method == "platt":
            return self.platt.predict(raw)
        if method == "temperature":
            return self.temp.predict(raw)
        if method == "isotonic":
            return self.isotonic.predict(raw)
        raise ValueError(f"Unknown calibration method: {method}")


def build_model_suite(seed: int = 42) -> Dict[str, Tuple[Any, bool]]:
    """Return dictionary of model_name -> (estimator, is_regressor)."""
    return {
        "logistic_l2": (
            Pipeline(
                [
                    ("imp", SimpleImputer(strategy="median")),
                    ("sc", StandardScaler()),
                    ("clf", LogisticRegression(C=0.5, max_iter=1000, random_state=seed)),
                ]
            ),
            False,
        ),
        "random_forest": (
            Pipeline(
                [
                    ("imp", SimpleImputer(strategy="median")),
                    (
                        "clf",
                        RandomForestClassifier(
                            n_estimators=300,
                            max_depth=10,
                            min_samples_leaf=5,
                            random_state=seed,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
            False,
        ),
        "hgb_classifier": (
            HistGradientBoostingClassifier(
                max_iter=250,
                learning_rate=0.04,
                max_depth=5,
                min_samples_leaf=15,
                l2_regularization=1.0,
                random_state=seed,
            ),
            False,
        ),
        "calibrated_ensemble": (
            VotingClassifier(
                estimators=[
                    (
                        "lr",
                        Pipeline(
                            [
                                ("imp", SimpleImputer(strategy="median")),
                                ("sc", StandardScaler()),
                                ("clf", LogisticRegression(C=0.5, max_iter=1000, random_state=seed)),
                            ]
                        ),
                    ),
                    (
                        "rf",
                        Pipeline(
                            [
                                ("imp", SimpleImputer(strategy="median")),
                                (
                                    "clf",
                                    RandomForestClassifier(
                                        n_estimators=250,
                                        max_depth=10,
                                        min_samples_leaf=5,
                                        random_state=seed,
                                        n_jobs=-1,
                                    ),
                                ),
                            ]
                        ),
                    ),
                    (
                        "hgb",
                        HistGradientBoostingClassifier(
                            max_iter=250,
                            learning_rate=0.04,
                            max_depth=5,
                            min_samples_leaf=15,
                            l2_regularization=1.0,
                            random_state=seed,
                        ),
                    ),
                ],
                voting="soft",
                weights=[1.0, 1.0, 2.0],
            ),
            False,
        ),
        "mlp_meta": (
            TorchMLPWrapper(hidden=64, epochs=120, lr=2e-3, weight_decay=1e-3, seed=seed),
            False,
        ),
        "hgb_error_reg": (
            HistGradientBoostingRegressor(
                loss="squared_error",
                max_iter=250,
                learning_rate=0.04,
                max_depth=5,
                min_samples_leaf=15,
                l2_regularization=1.0,
                random_state=seed,
            ),
            True,
        ),
    }


def fit_calibrated_model(
    name: str,
    estimator: Any,
    is_regressor: bool,
    df_train: pd.DataFrame,
    y_fail_train: np.ndarray,
    err_train: np.ndarray,
    df_cal: pd.DataFrame,
    y_fail_cal: np.ndarray,
    feature_cols: List[str],
) -> FittedFailureModel:
    """Fit failure model strictly on df_train, then fit post-hoc calibrators strictly on df_cal."""
    X_tr = df_train[feature_cols].to_numpy(dtype=np.float64)
    X_ca = df_cal[feature_cols].to_numpy(dtype=np.float64)

    if is_regressor:
        y_target = np.log1p(np.maximum(err_train, 0.0) * 10.0)
        estimator.fit(X_tr, y_target)
        raw_cal_pred = estimator.predict(X_ca)
        # Convert continuous regression output monotonically into (0, 1) using train median/std
        med = float(np.median(y_target))
        scale = max(float(np.std(y_target)), 1e-4)
        # Wrap monotonic scaling cleanly by storing on estimator
        estimator._cal_med = med
        estimator._cal_scale = scale
        raw_cal = 1.0 / (1.0 + np.exp(-np.clip((raw_cal_pred - med) / scale, -10.0, 10.0)))
    else:
        estimator.fit(X_tr, y_fail_train)
        raw_cal = np.clip(estimator.predict_proba(X_ca)[:, 1], 1e-6, 1.0 - 1e-6)

    platt = PlattCalibrator().fit(raw_cal, y_fail_cal)
    temp = TemperatureCalibrator().fit(raw_cal, y_fail_cal)
    iso = IsotonicCalibrator().fit(raw_cal, y_fail_cal)

    fitted = FittedFailureModel(
        name=name,
        feature_cols=list(feature_cols),
        estimator=estimator,
        is_regressor=is_regressor,
        platt=platt,
        temp=temp,
        isotonic=iso,
    )

    # Override predict_raw for regressor to use exact training standardization
    if is_regressor:
        med = estimator._cal_med
        scale = estimator._cal_scale

        def _predict_raw_reg(df: pd.DataFrame) -> np.ndarray:
            X = df[feature_cols].to_numpy(dtype=np.float64)
            p = estimator.predict(X)
            return np.clip(1.0 / (1.0 + np.exp(-np.clip((p - med) / scale, -10.0, 10.0))), 1e-6, 1.0 - 1e-6)

        fitted.predict_raw = _predict_raw_reg  # type: ignore[method-assign]

    return fitted


def compute_heuristic_risk_scores(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Compute classical zero-training heuristic risk scores (higher = more likely to fail)."""
    return {
        "heur_line_count": -df["n_segments"].to_numpy(dtype=np.float64),
        "heur_inlier_count": -df["inlier_count_total"].to_numpy(dtype=np.float64),
        "heur_inlier_len_ratio": -df["inlier_ratio_length"].to_numpy(dtype=np.float64),
        "heur_bootstrap_spread": df["boot_up_spread_mean_deg"].to_numpy(dtype=np.float64),
    }


def compute_feature_importances(
    fitted: FittedFailureModel,
    df_eval: pd.DataFrame,
    y_eval: np.ndarray,
    n_repeats: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    """Compute permutation AUROC feature importance on held-out evaluation split."""
    X = df_eval[fitted.feature_cols].to_numpy(dtype=np.float64)
    res = permutation_importance(
        fitted.estimator,
        X,
        y_eval,
        scoring="roc_auc" if not fitted.is_regressor else "neg_mean_squared_error",
        n_repeats=n_repeats,
        random_state=seed,
        n_jobs=-1,
    )
    imp_df = pd.DataFrame(
        {
            "feature": fitted.feature_cols,
            "importance_mean": res.importances_mean,
            "importance_std": res.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)
    return imp_df
