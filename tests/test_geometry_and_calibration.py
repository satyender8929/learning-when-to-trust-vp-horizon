"""Unit tests verifying projective geometry invariants, RANSAC V3 accuracy, and calibration validity."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.classical.geometry import (
    compute_auc,
    gravity_angular_error_deg,
    horizon_error_hlw,
    horizon_line_endpoints,
    segment_vp_angular_residuals_deg,
    up_to_horizon_line,
    vp_angular_errors_deg,
)
from src.classical.line_detector import LineDetectionResult
from src.classical.ransac_vp import estimate_vp_and_horizon
from src.datasets.schema import (
    default_intrinsic_matrix,
    roll_pitch_deg_to_up_vector,
    up_vector_to_roll_pitch_deg,
)
from src.learning.calibration import (
    PlattCalibrator,
    compute_ece,
    conformal_selective_risk_control,
)
from src.learning.gating import compute_risk_coverage


class TestProjectiveGeometry(unittest.TestCase):
    def test_roll_pitch_roundtrip(self) -> None:
        for roll in [-60.0, -15.3, 0.0, 12.7, 45.0, 110.0]:
            for pitch in [-45.0, -10.5, 0.0, 8.2, 35.0]:
                up = roll_pitch_deg_to_up_vector(roll, pitch)
                self.assertAlmostEqual(float(np.linalg.norm(up)), 1.0, places=9)
                r2, p2 = up_vector_to_roll_pitch_deg(up)
                self.assertAlmostEqual(roll, r2, places=6)
                self.assertAlmostEqual(pitch, p2, places=6)

    def test_horizon_line_projective_identity(self) -> None:
        K = default_intrinsic_matrix(640, 480, focal_scale=1.1)
        K_inv = np.linalg.inv(K)
        up = roll_pitch_deg_to_up_vector(12.0, -8.5)
        yl, yr, ok = horizon_line_endpoints(up, K, 640, 480)
        self.assertTrue(ok)
        # Every point on horizon must satisfy up^T (K^-1 [x, y, 1]^T) == 0
        for x, y in [(0.0, yl), (640.0, yr), (320.0, 0.5 * (yl + yr))]:
            ray = K_inv @ np.array([x, y, 1.0])
            self.assertAlmostEqual(float(np.dot(up, ray)), 0.0, places=9)

    def test_horizon_error_zero_for_identical(self) -> None:
        K = default_intrinsic_matrix(640, 480)
        up = roll_pitch_deg_to_up_vector(-5.0, 11.0)
        self.assertAlmostEqual(horizon_error_hlw(up, up, K, 640, 480), 0.0, places=10)
        self.assertAlmostEqual(gravity_angular_error_deg(up, up), 0.0, places=10)

    def test_midpoint_residual_infinite_vp(self) -> None:
        # Pure vertical lines with level camera => vertical VP at infinity [0, -1, 0]
        K = default_intrinsic_matrix(640, 480)
        vp_inf = np.array([0.0, -1.0, 0.0])
        segs = np.array([[100.0, 50.0, 100.0, 350.0], [500.0, 20.0, 500.0, 420.0]])
        res = segment_vp_angular_residuals_deg(segs, vp_inf, K)
        self.assertTrue(np.all(res < 1e-6))

    def test_synthetic_manhattan_recovery_v3(self) -> None:
        # Synthesize clean 3-VP Manhattan line segments with 20% random outliers
        rng = np.random.default_rng(7)
        K = default_intrinsic_matrix(640, 480, focal_scale=1.0)
        up_true = roll_pitch_deg_to_up_vector(7.5, -11.0)
        # Build orthonormal frame
        tmp = np.array([1.0, 0.0, 0.0])
        h1 = np.cross(up_true, tmp)
        h1 /= np.linalg.norm(h1)
        h2 = np.cross(up_true, h1)
        vps_true = np.stack([up_true, h1, h2], axis=0)

        segs = []
        for k in range(3):
            vp_h = K @ vps_true[k]
            for _ in range(25):
                mx = rng.uniform(60, 580)
                my = rng.uniform(60, 420)
                dx = vp_h[0] - vp_h[2] * mx
                dy = vp_h[1] - vp_h[2] * my
                norm = np.hypot(dx, dy)
                ux, uy = dx / norm, dy / norm
                half_l = rng.uniform(30, 80)
                segs.append([mx - half_l * ux, my - half_l * uy, mx + half_l * ux, my + half_l * uy])
        # Add 15 random outlier segments
        for _ in range(15):
            x1, y1 = rng.uniform(40, 600), rng.uniform(40, 440)
            ang = rng.uniform(0, np.pi)
            l = rng.uniform(20, 60)
            segs.append([x1, y1, x1 + l * np.cos(ang), y1 + l * np.sin(ang)])

        segs_arr = np.array(segs, dtype=np.float64)
        lens = np.hypot(segs_arr[:, 2] - segs_arr[:, 0], segs_arr[:, 3] - segs_arr[:, 1])
        angs = np.mod(np.arctan2(segs_arr[:, 3] - segs_arr[:, 1], segs_arr[:, 2] - segs_arr[:, 0]), np.pi)
        det = LineDetectionResult(
            segments=segs_arr, lengths=lens, angles_rad=angs,
            work_width=640, work_height=480, scale_x=1.0, scale_y=1.0,
            edge_density_total=0.05, edge_density_top=0.05, edge_density_bottom=0.05,
            coherence_mean=0.8, coherence_std=0.1, laplacian_sharpness=5.0, detect_time_ms=1.0,
        )
        est = estimate_vp_and_horizon(det, K, variant="irls_full", compute_bootstrap=True, seed=42)
        grav_err = gravity_angular_error_deg(est.up_pred, up_true, sign_invariant=True)
        _, vp_mean = vp_angular_errors_deg(est.vps_pred, vps_true)
        self.assertLess(grav_err, 0.25)
        self.assertLess(vp_mean, 0.25)
        self.assertLess(est.bootstrap_up_spread_mean_deg, 0.5)

    def test_spherical_normalized_residual_identity_on_telephoto(self) -> None:
        # Verify sin(e_i) == |n_i^T v_k| / ||m_i x v_k|| on narrow-FoV telephoto camera (f = 5000 px!)
        from src.classical.geometry import segments_to_calibrated_normals
        K_tele = default_intrinsic_matrix(640, 480, focal_scale=7.8)  # f ~ 5000 px
        segs = np.array([
            [120.0, 140.0, 290.0, 225.0],
            [420.0, 90.0, 355.0, 210.0],
            [80.0, 400.0, 260.0, 275.0],
        ])
        vp_finite = roll_pitch_deg_to_up_vector(3.0, 86.0)  # finite VP near image center!
        normals, mids, _, _ = segments_to_calibrated_normals(segs, K_tele)
        e_2d_deg = segment_vp_angular_residuals_deg(segs, vp_finite, K_tele, normals)
        si = np.linalg.norm(np.cross(mids, vp_finite[None, :]), axis=1)
        e_sph_deg = np.degrees(np.arcsin(np.clip(np.abs(normals @ vp_finite) / si, 0.0, 1.0)))
        np.testing.assert_allclose(e_2d_deg, e_sph_deg, atol=0.15)


class TestCalibrationAndRiskControl(unittest.TestCase):
    def test_platt_improves_overconfident_probs(self) -> None:
        rng = np.random.default_rng(123)
        z = rng.normal(0.0, 2.0, size=1000)
        true_p = 1.0 / (1.0 + np.exp(-z))
        y = (rng.uniform(0, 1, size=1000) < true_p).astype(int)
        # Artificially overconfident raw predictions (logit scaled by 3x)
        raw_p = 1.0 / (1.0 + np.exp(-3.0 * z))
        cal = PlattCalibrator().fit(raw_p[:500], y[:500])
        cal_p = cal.predict(raw_p[500:])
        ece_before, _, _ = compute_ece(y[500:], raw_p[500:])
        ece_after, _, _ = compute_ece(y[500:], cal_p)
        self.assertLess(ece_after, ece_before)

    def test_conformal_risk_and_aurc(self) -> None:
        rng = np.random.default_rng(99)
        scores = rng.uniform(0, 1, size=800)
        y = (rng.uniform(0, 1, size=800) < scores).astype(int)
        errs = np.where(y == 1, rng.uniform(0.1, 0.5, size=800), rng.uniform(0.0, 0.03, size=800))
        res = conformal_selective_risk_control(
            scores[:400], y[:400], scores[400:], y[400:], errs[400:], alphas=[0.10, 0.20], delta=0.05
        )
        for r in res:
            self.assertLessEqual(r.test_empirical_risk, r.target_alpha + 0.03)
        rc = compute_risk_coverage("test", scores[400:], errs[400:], y[400:])
        self.assertGreaterEqual(rc.e_aurc, 0.0)
        self.assertLess(rc.mean_risks[0], rc.mean_risks[-1])


if __name__ == "__main__":
    unittest.main()
