"""Projective geometry and evaluation metrics for VP, horizon, and camera orientation."""

from __future__ import annotations

from itertools import permutations
from typing import Optional

import numpy as np


def normalize_vec(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Normalize a 1D vector or row-wise 2D array to unit length."""
    v = np.asarray(v, dtype=np.float64)
    if v.ndim == 1:
        n = np.linalg.norm(v)
        return v / n if n > eps else v
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(n > eps, v / np.maximum(n, eps), v)


def up_to_horizon_line(up: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Return homogeneous horizon line l = [a, b, c] in pixel coords (a*x + b*y + c = 0).

    Since the horizon is the image of points at infinity perpendicular to zenith u:
      u^T (K^-1 [x, y, 1]^T) = 0  <=>  (K^-T u)^T [x, y, 1]^T = 0.
    Normalized so that sqrt(a^2 + b^2) = 1 when possible.
    """
    u = normalize_vec(up)
    K_inv_T = np.linalg.inv(K).T
    line = K_inv_T @ u
    ab_norm = np.hypot(line[0], line[1])
    if ab_norm > 1e-12:
        line = line / ab_norm
        # Canonical sign: b <= 0 so normal points roughly upward
        if line[1] > 0:
            line = -line
    return line


def horizon_line_endpoints(
    up: np.ndarray, K: np.ndarray, width: int, height: int
) -> tuple[float, float, bool]:
    """Compute horizon y-coordinates at x=0 (left) and x=width (right).

    Returns (y_left, y_right, is_valid). If horizon is nearly vertical (|b| tiny),
    returns (nan, nan, False).
    """
    a, b, c = up_to_horizon_line(up, K)
    if abs(b) < 1e-4:
        return float("nan"), float("nan"), False
    y_left = -(a * 0.0 + c) / b
    y_right = -(a * float(width) + c) / b
    return float(y_left), float(y_right), True


def horizon_error_hlw(
    up_pred: np.ndarray,
    up_gt: np.ndarray,
    K_gt: np.ndarray,
    width: int,
    height: int,
    K_pred: Optional[np.ndarray] = None,
    cap: float = 1.0,
) -> float:
    """Compute standard HLW / Workman et al. (2016) horizon line error.

    E_hor = (1 / H) * max_{x in [0, W]} |y_pred(x) - y_gt(x)|
          = (1 / H) * max(|y_pred(0) - y_gt(0)|, |y_pred(W) - y_gt(W)|)

    Handles degenerate nearly-vertical predicted horizons cleanly by capping at `cap`
    (1.0 = full image height).
    """
    Kp = K_gt if K_pred is None else K_pred
    yl_gt, yr_gt, valid_gt = horizon_line_endpoints(up_gt, K_gt, width, height)
    if not valid_gt:
        # Rare extreme roll ~90 deg in GT: fallback to angular gravity error proxy
        ang = gravity_angular_error_deg(up_pred, up_gt, sign_invariant=True)
        return float(min(cap, np.tan(np.radians(min(ang, 85.0))) * 0.5))

    yl_pr, yr_pr, valid_pr = horizon_line_endpoints(up_pred, Kp, width, height)
    if not valid_pr or not np.isfinite(yl_pr) or not np.isfinite(yr_pr):
        return float(cap)

    err = max(abs(yl_pr - yl_gt), abs(yr_pr - yr_gt)) / float(height)
    return float(min(cap, err))


def gravity_angular_error_deg(
    up_pred: np.ndarray, up_gt: np.ndarray, sign_invariant: bool = False
) -> float:
    """3D angular error (degrees) between predicted and ground-truth zenith/gravity vectors.

    If sign_invariant=True, computes acos(|u_pred . u_gt|) (axis error in [0, 90]),
    else acos(u_pred . u_gt) in [0, 180].
    """
    u1 = normalize_vec(up_pred)
    u2 = normalize_vec(up_gt)
    dot = float(np.dot(u1, u2))
    if sign_invariant:
        dot = abs(dot)
    dot = float(np.clip(dot, -1.0, 1.0))
    return float(np.degrees(np.arccos(dot)))


def roll_pitch_errors_deg(
    up_pred: np.ndarray, up_gt: np.ndarray
) -> tuple[float, float]:
    """Compute absolute roll error and pitch error in degrees (wrapped cleanly to [0, 180])."""
    u1 = normalize_vec(up_pred)
    u2 = normalize_vec(up_gt)
    # Pitch error
    p1 = np.degrees(np.arcsin(np.clip(u1[2], -1.0, 1.0)))
    p2 = np.degrees(np.arcsin(np.clip(u2[2], -1.0, 1.0)))
    pitch_err = abs(float(p1 - p2))

    # Roll error (shortest angular distance on circle)
    r1 = np.degrees(np.arctan2(-u1[0], -u1[1]))
    r2 = np.degrees(np.arctan2(-u2[0], -u2[1]))
    diff = (r1 - r2 + 180.0) % 360.0 - 180.0
    roll_err = abs(float(diff))
    return roll_err, pitch_err


def vp_angular_errors_deg(
    vps_pred: np.ndarray, vps_gt: np.ndarray
) -> tuple[np.ndarray, float]:
    """Optimal assignment angular error (degrees) between 3 predicted VPs and 3 GT Manhattan VPs.

    Vanishing points are projective directions (sign-invariant: v == -v).
    Returns:
      - per_vp_errors: array of 3 angular errors (deg) for optimal permutation
      - mean_error: mean across the 3 VPs
    """
    vp_p = normalize_vec(np.asarray(vps_pred, dtype=np.float64).reshape(3, 3))
    vp_g = normalize_vec(np.asarray(vps_gt, dtype=np.float64).reshape(3, 3))

    # Pairwise sign-invariant angle matrix (3x3)
    dots = np.clip(np.abs(vp_p @ vp_g.T), 0.0, 1.0)
    angles = np.degrees(np.arccos(dots))

    best_perm = None
    best_sum = float("inf")
    for perm in permutations(range(3)):
        s = angles[0, perm[0]] + angles[1, perm[1]] + angles[2, perm[2]]
        if s < best_sum:
            best_sum = s
            best_perm = perm

    per_vp = np.array([angles[i, best_perm[i]] for i in range(3)], dtype=np.float64)
    return per_vp, float(np.mean(per_vp))


def compute_auc(errors: np.ndarray, max_threshold: float, n_steps: int = 1000) -> float:
    """Compute standard Area Under the Accuracy Curve (AUC) up to `max_threshold`.

    Matches HLW (max_threshold=0.25) and NeurVPS/CONSAC VP AA@k (max_threshold=3,5,10 deg).
    Returns value in [0, 1] (multiply by 100 for percentage).
    """
    errs = np.asarray(errors, dtype=np.float64)
    errs = errs[np.isfinite(errs)]
    if len(errs) == 0:
        return 0.0
    thresholds = np.linspace(0.0, max_threshold, n_steps)
    acc = np.mean(errs[:, None] <= thresholds[None, :], axis=0)
    return float(np.trapz(acc, thresholds) / max_threshold)


def segments_to_calibrated_normals(
    segments: np.ndarray, K: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert 2D line segments (N, 4) [x1, y1, x2, y2] to calibrated Gaussian-sphere geometry.

    Returns:
      - normals: (N, 3) unit great-circle normal vectors n_i = normalize(p1_cal x p2_cal)
      - midpoints_cal: (N, 3) unit ray through segment midpoint in calibrated coords
      - lengths_px: (N,) pixel lengths
      - angles_rad: (N,) 2D line orientation angles in [0, pi)
    """
    if len(segments) == 0:
        empty3 = np.zeros((0, 3), dtype=np.float64)
        empty1 = np.zeros((0,), dtype=np.float64)
        return empty3, empty3, empty1, empty1

    segs = np.asarray(segments, dtype=np.float64)
    x1, y1, x2, y2 = segs[:, 0], segs[:, 1], segs[:, 2], segs[:, 3]
    dx = x2 - x1
    dy = y2 - y1
    lengths_px = np.hypot(dx, dy)
    angles_rad = np.mod(np.arctan2(dy, dx), np.pi)

    K_inv = np.linalg.inv(K)
    ones = np.ones_like(x1)
    p1_h = np.stack([x1, y1, ones], axis=1)  # (N, 3)
    p2_h = np.stack([x2, y2, ones], axis=1)  # (N, 3)
    pm_h = 0.5 * (p1_h + p2_h)

    p1_c = (K_inv @ p1_h.T).T
    p2_c = (K_inv @ p2_h.T).T
    pm_c = normalize_vec((K_inv @ pm_h.T).T)

    normals = normalize_vec(np.cross(p1_c, p2_c))
    return normals, pm_c, lengths_px, angles_rad


def segment_vp_angular_residuals_deg(
    segments: np.ndarray,
    vp: np.ndarray,
    K: np.ndarray,
    normals: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute geometrically well-conditioned midpoint-to-VP angular residual (degrees).

    For each segment (p1, p2) with midpoint m, we form the ideal line connecting m to
    the projected VP in image space (equivalently in calibrated space: plane normal
    n_ideal = normalize(m_cal x vp)) and measure the angle between the observed segment
    direction and the ideal line through m and vp!

    Actually, in 2D pixel space this is super clean and exact even for VPs at infinity:
      - Project vp via K @ vp = [vx, vy, vz].
      - Direction from midpoint m=(mx,my) to vp is d_ideal = [vx - vz*mx, vy - vz*my].
      - Angle between segment vector [x2-x1, y2-y1] and d_ideal in [0, 90] deg!
    This avoids the bias of raw Gaussian-sphere dot products |n^T v| for lines far from the
    principal point or near the VP!
    """
    if len(segments) == 0:
        return np.zeros((0,), dtype=np.float64)

    segs = np.asarray(segments, dtype=np.float64)
    vp_h = K @ normalize_vec(vp)  # homogeneous pixel coords [vx, vy, vz]
    mx = 0.5 * (segs[:, 0] + segs[:, 2])
    my = 0.5 * (segs[:, 1] + segs[:, 3])

    # Segment unit direction
    sx = segs[:, 2] - segs[:, 0]
    sy = segs[:, 3] - segs[:, 1]
    s_norm = np.hypot(sx, sy)
    sx = sx / np.maximum(s_norm, 1e-12)
    sy = sy / np.maximum(s_norm, 1e-12)

    # Ideal direction from midpoint to VP (exact for finite and infinite VPs!)
    ix = vp_h[0] - vp_h[2] * mx
    iy = vp_h[1] - vp_h[2] * my
    i_norm = np.hypot(ix, iy)

    # If VP lies almost exactly on the segment midpoint, fallback to calibrated normal angle
    valid = i_norm > 1e-6
    cos_ang = np.zeros(len(segs), dtype=np.float64)
    cos_ang[valid] = np.abs(sx[valid] * ix[valid] + sy[valid] * iy[valid]) / i_norm[valid]
    if not np.all(valid):
        if normals is not None:
            sin_fallback = np.clip(np.abs(normals[~valid] @ normalize_vec(vp)), 0.0, 1.0)
            cos_ang[~valid] = np.sqrt(np.maximum(0.0, 1.0 - sin_fallback**2))
        else:
            cos_ang[~valid] = 1.0

    cos_ang = np.clip(cos_ang, 0.0, 1.0)
    return np.degrees(np.arccos(cos_ang))
