"""Person A: Vanishing-Point & Horizon Estimation with Progressive RANSAC Ablations.

Implements a 4-stage progressive ablation hierarchy:
  - V0 (`baseline`):        Unweighted uniform 2-line sequential RANSAC + binary inlier count.
  - V1 (`length_msac`):     Length-weighted importance sampling + truncated quadratic MSAC scoring.
  - V2 (`manhattan_ortho`): Minimal 3-line SO(3) Manhattan-orthogonal joint RANSAC (Tardif/Bazin).
  - V3 (`irls_full`):       V2 + Lie-algebra so(3) Huber-weighted IRLS manifold refinement,
                            plus Fisher-information Hessian conditioning & multi-restart stability.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Literal, Optional

import numpy as np

from .geometry import (
    gravity_angular_error_deg,
    horizon_line_endpoints,
    normalize_vec,
    segment_vp_angular_residuals_deg,
    segments_to_calibrated_normals,
)
from .line_detector import LineDetectionResult

VariantName = Literal["baseline", "length_msac", "manhattan_ortho", "irls_full"]


@dataclass
class ClassicalEstimate:
    """Output of the classical VP & horizon estimation pipeline plus internal diagnostics."""

    variant: str
    up_pred: np.ndarray                 # (3,) unit zenith vector in OpenCV camera coords
    vps_pred: np.ndarray                # (3, 3) rows: [up_pred, horiz_vp1, horiz_vp2]
    R_pred: np.ndarray                  # (3, 3) estimated Manhattan rotation (rows = VPs)
    roll_pred_deg: float
    pitch_pred_deg: float
    horizon_y_left: float               # in working coords
    horizon_y_right: float              # in working coords
    total_time_ms: float
    ransac_time_ms: float
    # Consensus & uncertainty diagnostics (used by Person B's failure predictor)
    best_score: float
    second_best_score: float
    inlier_count_total: int
    inlier_counts_per_vp: np.ndarray    # (3,) [vert, h1, h2]
    inlier_length_per_vp: np.ndarray    # (3,)
    inlier_residuals_deg: np.ndarray    # residuals of all assigned inliers
    all_min_residuals_deg: np.ndarray   # min residual per segment
    fisher_eigenvalues: np.ndarray      # (3,) descending eigenvalues of so(3) Hessian
    vp_normal_conds: np.ndarray         # (3,) condition numbers per VP normal matrix
    bootstrap_up_spread_mean_deg: float
    bootstrap_up_spread_max_deg: float
    bootstrap_up_spread_std_deg: float
    bootstrap_hor_spread: float
    is_degenerate: bool = False
    extra: dict = field(default_factory=dict)


def _rodrigues_exp(omega: np.ndarray) -> np.ndarray:
    """Exponential map exp([omega]_x) from so(3) to SO(3)."""
    theta = float(np.linalg.norm(omega))
    if theta < 1e-10:
        return np.eye(3, dtype=np.float64)
    k = omega / theta
    K_mat = np.array(
        [[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + np.sin(theta) * K_mat + (1.0 - np.cos(theta)) * (K_mat @ K_mat)


def _canonicalize_frame(R: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Order 3 VP rows as [up_pred, h1, h2] with up_pred pointing upward (u_y <= 0)."""
    vps = normalize_vec(R.reshape(3, 3))
    vert_idx = int(np.argmax(np.abs(vps[:, 1])))
    up = vps[vert_idx].copy()
    if up[1] > 0:
        up = -up
    other_idxs = [i for i in range(3) if i != vert_idx]
    h1 = vps[other_idxs[0]].copy()
    h2 = vps[other_idxs[1]].copy()
    # Canonical ordering for horizontal VPs: h1 closer to image +x axis
    if abs(h2[0]) > abs(h1[0]):
        h1, h2 = h2, h1
    if h1[0] < 0:
        h1 = -h1
    # Ensure right-handed if orthonormal
    h2 = normalize_vec(h2)
    ordered = np.stack([up, h1, h2], axis=0)
    R_out = ordered.copy()
    if np.linalg.det(R_out) < 0:
        R_out[2] = -R_out[2]
    return up, ordered, R_out


def _precompute_seg_geometry(segments: np.ndarray):
    mx = 0.5 * (segments[:, 0] + segments[:, 2])
    my = 0.5 * (segments[:, 1] + segments[:, 3])
    sx = segments[:, 2] - segments[:, 0]
    sy = segments[:, 3] - segments[:, 1]
    s_norm = np.maximum(np.hypot(sx, sy), 1e-12)
    return mx, my, sx / s_norm, sy / s_norm


def _batch_residuals_deg(
    vps_batch: np.ndarray,  # (M, K_vp, 3)
    K: np.ndarray,
    mx: np.ndarray,
    my: np.ndarray,
    sx: np.ndarray,
    sy: np.ndarray,
) -> np.ndarray:
    """Vectorized midpoint-to-VP angular residual (degrees) for batch of VP hypotheses.

    Returns array of shape (M, K_vp, N) in [0, 90] degrees.
    """
    # Project VPs to homogeneous image coords: (M, K_vp, 3)
    vp_h = np.einsum("ij,mkj->mki", K, vps_batch)
    vx = vp_h[:, :, 0:1]  # (M, K_vp, 1)
    vy = vp_h[:, :, 1:2]
    vz = vp_h[:, :, 2:3]

    ix = vx - vz * mx[None, None, :]  # (M, K_vp, N)
    iy = vy - vz * my[None, None, :]
    inorm = np.hypot(ix, iy)

    dot = np.abs(ix * sx[None, None, :] + iy * sy[None, None, :])
    cos_ang = np.where(inorm > 1e-6, dot / np.maximum(inorm, 1e-6), 1.0)
    cos_ang = np.clip(cos_ang, 0.0, 1.0)
    return np.degrees(np.arccos(cos_ang))


def _sample_single_vp_ransac(
    segments: np.ndarray,
    normals: np.ndarray,
    lengths: np.ndarray,
    K: np.ndarray,
    rng: np.random.Generator,
    n_iters: int,
    angle_thresh_deg: float,
    length_weighted: bool,
    active_mask: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Single-VP 2-line RANSAC (used by V0 baseline and V1 length-weighted MSAC)."""
    if active_mask is None:
        active_idx = np.arange(len(segments))
    else:
        active_idx = np.flatnonzero(active_mask)

    if len(active_idx) < 2:
        return np.array([0.0, -1.0, 0.0], dtype=np.float64), 0.0, np.zeros(len(segments), dtype=bool)

    sub_norms = normals[active_idx]
    sub_lens = lengths[active_idx]
    if length_weighted and np.sum(sub_lens) > 1e-9:
        probs = sub_lens / np.sum(sub_lens)
    else:
        probs = None

    # Sample pairs vectorized
    idx_a = rng.choice(len(active_idx), size=n_iters, replace=True, p=probs)
    idx_b = rng.choice(len(active_idx), size=n_iters, replace=True, p=probs)
    valid_pair = idx_a != idx_b
    idx_a, idx_b = idx_a[valid_pair], idx_b[valid_pair]
    if len(idx_a) == 0:
        return np.array([0.0, -1.0, 0.0], dtype=np.float64), 0.0, np.zeros(len(segments), dtype=bool)

    cands = np.cross(sub_norms[idx_a], sub_norms[idx_b])
    cnorms = np.linalg.norm(cands, axis=1)
    keep = cnorms > 0.05
    if not np.any(keep):
        return np.array([0.0, -1.0, 0.0], dtype=np.float64), 0.0, np.zeros(len(segments), dtype=bool)

    cands = cands[keep] / cnorms[keep, None]  # (M, 3)
    mx, my, sx, sy = _precompute_seg_geometry(segments[active_idx])
    errs = _batch_residuals_deg(cands[:, None, :], K, mx, my, sx, sy)[:, 0, :]  # (M, N_act)

    if length_weighted:
        # Truncated quadratic MSAC weighted by segment length
        weights = sub_lens[None, :]
        scores = np.sum(weights * np.maximum(0.0, 1.0 - (errs / angle_thresh_deg) ** 2), axis=1)
    else:
        # Unweighted binary inlier count
        scores = np.sum(errs <= angle_thresh_deg, axis=1).astype(np.float64)

    best_i = int(np.argmax(scores))
    best_vp = cands[best_i]
    best_score = float(scores[best_i])
    inliers_full = np.zeros(len(segments), dtype=bool)
    inliers_full[active_idx] = errs[best_i] <= angle_thresh_deg
    return best_vp, best_score, inliers_full


def _run_sequential_3vp(
    segments: np.ndarray,
    normals: np.ndarray,
    lengths: np.ndarray,
    K: np.ndarray,
    rng: np.random.Generator,
    n_iters: int,
    angle_thresh_deg: float,
    length_weighted: bool,
) -> tuple[np.ndarray, float, float]:
    """V0 / V1: Sequential 3-VP RANSAC with deflation (no orthogonality enforcement)."""
    active = np.ones(len(segments), dtype=bool)
    vps = []
    total_score = 0.0
    per_iter = max(80, n_iters // 2)
    for k in range(3):
        vp, score, inl = _sample_single_vp_ransac(
            segments, normals, lengths, K, rng, per_iter, angle_thresh_deg, length_weighted, active
        )
        vps.append(vp)
        total_score += score
        active = active & (~inl)
    R = np.stack(vps, axis=0)
    # Estimate horizon from the two horizontal VPs if not orthogonal, or vertical VP
    # Keep raw VPs for YUD VP evaluation; canonicalize orders vertical first
    return R, total_score, 0.5 * total_score


def _run_manhattan_so3_ransac(
    segments: np.ndarray,
    normals: np.ndarray,
    lengths: np.ndarray,
    K: np.ndarray,
    rng: np.random.Generator,
    n_iters: int,
    angle_thresh_deg: float,
) -> tuple[np.ndarray, float, float]:
    """V2/V3 core: Minimal 3-line SO(3) Manhattan RANSAC with length-weighted MSAC scoring.

    Minimal solver (Tardif / Bazin 3-line orthogonal frame):
      - Line pair (a, b) -> v1 = normalize(n_a x n_b)
      - Third line c     -> v2 = normalize(v1 x n_c)   (guarantees v2 perp v1 and v2 perp n_c)
      - Third axis       -> v3 = v1 x v2               (exact SO(3) frame!)

    Also returns the score of the best *distinct* (>10 deg gravity separation) alternative
    hypothesis for ambiguity/margin diagnostics.
    """
    n = len(segments)
    if n < 3:
        return np.eye(3, dtype=np.float64), 0.0, 0.0

    probs = lengths / np.maximum(np.sum(lengths), 1e-9)
    # Oversample slightly to account for collinear degeneracies
    m_draw = int(n_iters * 1.4) + 32
    ia = rng.choice(n, size=m_draw, replace=True, p=probs)
    ib = rng.choice(n, size=m_draw, replace=True, p=probs)
    ic = rng.choice(n, size=m_draw, replace=True, p=probs)
    distinct = (ia != ib) & (ia != ic) & (ib != ic)
    ia, ib, ic = ia[distinct], ib[distinct], ic[distinct]
    if len(ia) == 0:
        return np.eye(3, dtype=np.float64), 0.0, 0.0

    v1 = np.cross(normals[ia], normals[ib])
    v1_n = np.linalg.norm(v1, axis=1)
    ok1 = v1_n > 0.05
    ia, ib, ic = ia[ok1], ib[ok1], ic[ok1]
    v1 = v1[ok1] / v1_n[ok1, None]

    v2 = np.cross(v1, normals[ic])
    v2_n = np.linalg.norm(v2, axis=1)
    ok2 = v2_n > 0.05
    if not np.any(ok2):
        return np.eye(3, dtype=np.float64), 0.0, 0.0

    v1 = v1[ok2][:n_iters]
    v2 = (v2[ok2] / v2_n[ok2, None])[:n_iters]
    v3 = np.cross(v1, v2)
    v3 = normalize_vec(v3)

    # Pure 3-line SO(3) minimal hypotheses (zero injected upright priors for clean ablation validity)
    hyps = np.stack([v1, v2, v3], axis=1)  # (M, 3, 3)

    mx, my, sx, sy = _precompute_seg_geometry(segments)
    # Vectorized angular residuals (M, 3, N)
    errs = _batch_residuals_deg(hyps, K, mx, my, sx, sy)
    min_errs = np.min(errs, axis=1)  # (M, N)

    # Length-weighted truncated quadratic MSAC
    scores = np.sum(
        lengths[None, :] * np.maximum(0.0, 1.0 - (min_errs / angle_thresh_deg) ** 2),
        axis=1,
    )

    best_idx = int(np.argmax(scores))
    best_R = hyps[best_idx]
    best_score = float(scores[best_idx])

    # Find best distinct alternative hypothesis (zenith vector differs by > 8 degrees)
    best_up, _, _ = _canonicalize_frame(best_R)
    # Extract zenith vector for each hypothesis
    vert_cols = np.argmax(np.abs(hyps[:, :, 1]), axis=1)
    all_ups = hyps[np.arange(len(hyps)), vert_cols, :]
    dots = np.clip(np.abs(all_ups @ best_up), 0.0, 1.0)
    ang_diff = np.degrees(np.arccos(dots))
    distinct_mask = ang_diff > 8.0
    second_best = float(np.max(scores[distinct_mask])) if np.any(distinct_mask) else 0.0

    return best_R, best_score, second_best


def _irls_refine_so3(
    R_init: np.ndarray,
    segments: np.ndarray,
    normals: np.ndarray,
    midpoints_cal: np.ndarray,
    lengths: np.ndarray,
    K: np.ndarray,
    angle_thresh_deg: float,
    huber_deg: float = 1.8,
    n_iters: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """V3: Spherical-normalized Lie-algebra so(3) Huber-IRLS with monotonic MSAC safeguard.

    Key geometric improvement over standard Gaussian-sphere IRLS:
      Raw sphere dot product r_raw = n_i^T v_k equals sin(alpha_{i,k}) * sin(e_i), where
      alpha_{i,k} = angle(m_i, v_k). On narrow-FoV / telephoto images, finite VPs near the
      image center have tiny sin(alpha_{i,k}), artificially shrinking their residuals and
      Jacobians relative to infinite VPs! Dividing r_raw and J_raw by
      s_{i,k} = max(||m_i x v_k||, 0.05) recovers the exact unbiased 2D angular residual
      sin(e_i) = (n_i^T v_k) / ||m_i x v_k||.
      Finally, a monotonic MSAC safeguard accepts R_refined only if it improves or preserves
      the image-space MSAC consensus score of R_init.
    """
    R = R_init.copy()
    if len(segments) < 3:
        return R, np.zeros(3, dtype=np.float64)

    def _msac_score(R_cand: np.ndarray) -> float:
        e_cand = np.min(
            np.stack(
                [segment_vp_angular_residuals_deg(segments, R_cand[k], K, normals) for k in range(3)],
                axis=0,
            ),
            axis=0,
        )
        return float(np.sum(lengths * np.maximum(0.0, 1.0 - (e_cand / angle_thresh_deg) ** 2)))

    init_score = _msac_score(R_init)
    best_R = R_init.copy()
    best_score = init_score

    huber_sin = np.sin(np.radians(huber_deg))
    assign_thresh = angle_thresh_deg * 1.5
    len_norm = lengths / max(float(np.mean(lengths)), 1e-6)
    H_final = np.zeros((3, 3), dtype=np.float64)

    for _ in range(n_iters):
        errs = np.stack(
            [segment_vp_angular_residuals_deg(segments, R[k], K, normals) for k in range(3)],
            axis=0,
        )  # (3, N)
        best_k = np.argmin(errs, axis=0)
        min_e = errs[best_k, np.arange(len(segments))]
        inliers = min_e <= assign_thresh
        if np.sum(inliers) < 3:
            break

        inl_idx = np.flatnonzero(inliers)
        vk = R[best_k[inl_idx]]         # (M, 3)
        ni = normals[inl_idx]           # (M, 3)
        mi = midpoints_cal[inl_idx]     # (M, 3)
        wi_len = len_norm[inl_idx]      # (M,)

        # Spherical normalization factor s_i = ||m_i x v_k|| = sin(angle(m_i, v_k))
        si = np.maximum(np.linalg.norm(np.cross(mi, vk), axis=1), 0.05)

        # Unbiased projective angular residual r_i = (n_i^T v_k) / s_i, Jacobian J_i = (v_k x n_i)^T / s_i
        r = np.sum(ni * vk, axis=1) / si
        J = np.cross(vk, ni) / si[:, None]

        # Huber weight x length weight
        abs_r = np.abs(r)
        w_huber = np.where(abs_r <= huber_sin, 1.0, huber_sin / np.maximum(abs_r, 1e-9))
        w = wi_len * w_huber

        H = (J.T * w[None, :]) @ J      # (3, 3) Fisher information matrix on so(3)
        g = J.T @ (w * r)
        H_final = H

        try:
            omega = -np.linalg.solve(H + 1e-4 * np.eye(3), g)
        except np.linalg.LinAlgError:
            break

        step_norm = float(np.linalg.norm(omega))
        if step_norm > 0.20:
            omega *= 0.20 / step_norm

        dR = _rodrigues_exp(omega)
        R = (dR @ R.T).T
        U, _, Vt = np.linalg.svd(R)
        R = U @ Vt
        if np.linalg.det(R) < 0:
            R[2] = -R[2]

        cur_score = _msac_score(R)
        if cur_score >= best_score:
            best_score = cur_score
            best_R = R.copy()

        if step_norm < 1e-5:
            break

    # Monotonic MSAC safeguard: never return an IRLS iterate strictly worse than RANSAC init
    R_out = best_R if best_score >= init_score else R_init.copy()

    eigvals = np.linalg.eigvalsh(H_final)[::-1]  # descending
    eigvals = np.maximum(eigvals, 0.0)
    return R_out, eigvals


def _compute_vp_normal_conds(
    normals: np.ndarray, lengths: np.ndarray, best_k: np.ndarray, inlier_mask: np.ndarray
) -> np.ndarray:
    """Compute geometric condition number of weighted normal matrix M_k = sum L_i n_i n_i^T per VP.

    For a well-triangulated VP, lines span diverse orientations around the VP, so the 2nd
    largest eigenvalue lambda_2 is comparable to lambda_1 (lambda_1 / lambda_2 small).
    For nearly-parallel or single-line support, lambda_2 -> 0 and condition number explodes!
    """
    conds = np.full(3, 100.0, dtype=np.float64)
    for k in range(3):
        m = inlier_mask & (best_k == k)
        if np.sum(m) < 2:
            conds[k] = 100.0
            continue
        nk = normals[m]
        wk = lengths[m] / max(float(np.sum(lengths[m])), 1e-9)
        M = (nk.T * wk[None, :]) @ nk
        ev = np.sort(np.maximum(np.linalg.eigvalsh(M), 0.0))[::-1]  # ev[0] >= ev[1] >= ev[2]
        # Ratio of 1st to 2nd eigenvalue measures spread of lines intersecting at VP k
        conds[k] = float(min(100.0, ev[0] / max(ev[1], 1e-6)))
    return conds


def estimate_vp_and_horizon(
    det: LineDetectionResult,
    K_work: np.ndarray,
    variant: VariantName = "irls_full",
    ransac_iters: int = 400,
    angle_thresh_deg: float = 2.5,
    bootstrap_restarts: int = 5,
    irls_iters: int = 10,
    irls_huber_deg: float = 2.0,
    seed: int = 42,
    compute_bootstrap: bool = True,
) -> ClassicalEstimate:
    """Run classical VP & horizon estimation for the specified ablation variant."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    segments = det.segments
    lengths = det.lengths

    # Degenerate scene: fewer than 3 detected segments -> emit level camera prior & flag degenerate
    if len(segments) < 3:
        up_default = np.array([0.0, -1.0, 0.0], dtype=np.float64)
        R_default = np.array(
            [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
        )
        yl, yr, _ = horizon_line_endpoints(up_default, K_work, det.work_width, det.work_height)
        ransac_ms = (time.perf_counter() - t0) * 1000.0
        return ClassicalEstimate(
            variant=variant,
            up_pred=up_default,
            vps_pred=R_default.copy(),
            R_pred=R_default,
            roll_pred_deg=0.0,
            pitch_pred_deg=0.0,
            horizon_y_left=yl,
            horizon_y_right=yr,
            total_time_ms=det.detect_time_ms + ransac_ms,
            ransac_time_ms=ransac_ms,
            best_score=0.0,
            second_best_score=0.0,
            inlier_count_total=0,
            inlier_counts_per_vp=np.zeros(3, dtype=np.int64),
            inlier_length_per_vp=np.zeros(3, dtype=np.float64),
            inlier_residuals_deg=np.zeros(0, dtype=np.float64),
            all_min_residuals_deg=np.zeros(len(segments), dtype=np.float64),
            fisher_eigenvalues=np.zeros(3, dtype=np.float64),
            vp_normal_conds=np.full(3, 100.0, dtype=np.float64),
            bootstrap_up_spread_mean_deg=45.0,
            bootstrap_up_spread_max_deg=45.0,
            bootstrap_up_spread_std_deg=20.0,
            bootstrap_hor_spread=1.0,
            is_degenerate=True,
        )

    normals, midpoints_cal, _, _ = segments_to_calibrated_normals(segments, K_work)

    # Core RANSAC variant execution
    fisher_eigs = np.zeros(3, dtype=np.float64)
    if variant == "baseline":
        R_raw, best_score, second_best = _run_sequential_3vp(
            segments, normals, lengths, K_work, rng, ransac_iters, angle_thresh_deg, length_weighted=False
        )
    elif variant == "length_msac":
        R_raw, best_score, second_best = _run_sequential_3vp(
            segments, normals, lengths, K_work, rng, ransac_iters, angle_thresh_deg, length_weighted=True
        )
    elif variant == "manhattan_ortho":
        R_raw, best_score, second_best = _run_manhattan_so3_ransac(
            segments, normals, lengths, K_work, rng, ransac_iters, angle_thresh_deg
        )
    elif variant == "irls_full":
        R_init, best_score, second_best = _run_manhattan_so3_ransac(
            segments, normals, lengths, K_work, rng, ransac_iters, angle_thresh_deg
        )
        R_raw, fisher_eigs = _irls_refine_so3(
            R_init, segments, normals, midpoints_cal, lengths, K_work, angle_thresh_deg, irls_huber_deg, irls_iters
        )
    else:
        raise ValueError(f"Unknown variant: {variant}")

    up_pred, vps_ordered, R_pred = _canonicalize_frame(R_raw)

    # For non-orthogonal V0/V1, derive zenith cleanly from horizontal VP cross-product if vertical is weak,
    # otherwise use vertical VP directly (consistent with standard sequential VP pipelines)
    if variant in ("baseline", "length_msac"):
        # Check cross product of horizontal VPs h1 x h2 vs detected vertical VP
        h_cross = np.cross(vps_ordered[1], vps_ordered[2])
        if np.linalg.norm(h_cross) > 0.2:
            h_cross /= np.linalg.norm(h_cross)
            if h_cross[1] > 0:
                h_cross = -h_cross
            # If vertical VP had fewer inliers than both horizontals, h1 x h2 defines horizon normal
            e_v = segment_vp_angular_residuals_deg(segments, vps_ordered[0], K_work, normals)
            e_h1 = segment_vp_angular_residuals_deg(segments, vps_ordered[1], K_work, normals)
            e_h2 = segment_vp_angular_residuals_deg(segments, vps_ordered[2], K_work, normals)
            if np.sum(e_v <= angle_thresh_deg) < min(
                np.sum(e_h1 <= angle_thresh_deg), np.sum(e_h2 <= angle_thresh_deg)
            ) and abs(h_cross[1]) > 0.5:
                up_pred = h_cross

    # Compute per-VP residuals & inlier diagnostics
    errs_all = np.stack(
        [segment_vp_angular_residuals_deg(segments, vps_ordered[k], K_work, normals) for k in range(3)],
        axis=0,
    )  # (3, N)
    best_k = np.argmin(errs_all, axis=0)
    min_errs = errs_all[best_k, np.arange(len(segments))]
    inlier_mask = min_errs <= angle_thresh_deg

    inlier_counts = np.array([int(np.sum(inlier_mask & (best_k == k))) for k in range(3)], dtype=np.int64)
    inlier_lens = np.array([float(np.sum(lengths[inlier_mask & (best_k == k)])) for k in range(3)], dtype=np.float64)
    vp_conds = _compute_vp_normal_conds(normals, lengths, best_k, inlier_mask)

    # If fisher_eigs wasn't computed (V0-V2), compute it quickly on the current frame for diagnostics
    if variant != "irls_full":
        _, fisher_eigs = _irls_refine_so3(
            R_pred, segments, normals, midpoints_cal, lengths, K_work, angle_thresh_deg, irls_huber_deg, n_iters=1
        )

    # Recompute MSAC score consistently on final ordered frame
    final_msac_score = float(
        np.sum(lengths * np.maximum(0.0, 1.0 - (min_errs / angle_thresh_deg) ** 2))
    )
    if variant in ("manhattan_ortho", "irls_full"):
        best_score = max(best_score, final_msac_score)

    # Fast multi-restart bootstrap stability diagnostic (key failure-prediction signal!)
    b_mean, b_max, b_std, b_hor = 0.0, 0.0, 0.0, 0.0
    if compute_bootstrap and bootstrap_restarts >= 2:
        boot_ups = [up_pred]
        boot_hy = []
        yl0, yr0, ok0 = horizon_line_endpoints(up_pred, K_work, det.work_width, det.work_height)
        if ok0:
            boot_hy.append(0.5 * (yl0 + yr0) / float(det.work_height))
        sub_iters = max(60, ransac_iters // 4)
        for r_idx in range(bootstrap_restarts - 1):
            sub_rng = np.random.default_rng(seed + 1009 * (r_idx + 1))
            # Subsample 80% of segments (jackknife/bootstrap perturbation!)
            n_sub = max(3, int(0.8 * len(segments)))
            sub_idx = sub_rng.choice(len(segments), size=n_sub, replace=False)
            R_b, _, _ = _run_manhattan_so3_ransac(
                segments[sub_idx], normals[sub_idx], lengths[sub_idx], K_work, sub_rng, sub_iters, angle_thresh_deg
            )
            if variant == "irls_full":
                R_b, _ = _irls_refine_so3(
                    R_b, segments[sub_idx], normals[sub_idx], midpoints_cal[sub_idx], lengths[sub_idx], K_work, angle_thresh_deg, irls_huber_deg, n_iters=4
                )
            up_b, _, _ = _canonicalize_frame(R_b)
            boot_ups.append(up_b)
            ylb, yrb, okb = horizon_line_endpoints(up_b, K_work, det.work_width, det.work_height)
            if okb:
                boot_hy.append(0.5 * (ylb + yrb) / float(det.work_height))

        # Pairwise angular dispersion among bootstrap zenith estimates
        pair_angs = []
        for i in range(len(boot_ups)):
            for j in range(i + 1, len(boot_ups)):
                pair_angs.append(gravity_angular_error_deg(boot_ups[i], boot_ups[j], sign_invariant=True))
        if pair_angs:
            b_mean = float(np.mean(pair_angs))
            b_max = float(np.max(pair_angs))
            b_std = float(np.std(pair_angs))
        b_hor = float(np.std(boot_hy)) if len(boot_hy) >= 2 else 1.0

    # Roll, pitch, horizon endpoints
    pitch_deg = float(np.degrees(np.arcsin(np.clip(up_pred[2], -1.0, 1.0))))
    roll_deg = float(np.degrees(np.arctan2(-up_pred[0], -up_pred[1])))
    yl, yr, _ = horizon_line_endpoints(up_pred, K_work, det.work_width, det.work_height)

    ransac_ms = (time.perf_counter() - t0) * 1000.0
    return ClassicalEstimate(
        variant=variant,
        up_pred=up_pred,
        vps_pred=vps_ordered,
        R_pred=R_pred,
        roll_pred_deg=roll_deg,
        pitch_pred_deg=pitch_deg,
        horizon_y_left=yl,
        horizon_y_right=yr,
        total_time_ms=det.detect_time_ms + ransac_ms,
        ransac_time_ms=ransac_ms,
        best_score=float(best_score),
        second_best_score=float(second_best),
        inlier_count_total=int(np.sum(inlier_mask)),
        inlier_counts_per_vp=inlier_counts,
        inlier_length_per_vp=inlier_lens,
        inlier_residuals_deg=min_errs[inlier_mask],
        all_min_residuals_deg=min_errs,
        fisher_eigenvalues=fisher_eigs,
        vp_normal_conds=vp_conds,
        bootstrap_up_spread_mean_deg=b_mean,
        bootstrap_up_spread_max_deg=b_max,
        bootstrap_up_spread_std_deg=b_std,
        bootstrap_hor_spread=b_hor,
        is_degenerate=False,
    )
