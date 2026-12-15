"""Person A: Adaptive Canny + Probabilistic Hough line segment detector and fast edge diagnostics."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class LineDetectionResult:
    """Detected 2D line segments (in resized working image coordinates) plus fast low-level diagnostics."""

    segments: np.ndarray        # (N, 4) float64 [x1, y1, x2, y2] in working resolution
    lengths: np.ndarray         # (N,) float64 pixel lengths
    angles_rad: np.ndarray      # (N,) float64 angles in [0, pi)
    work_width: int
    work_height: int
    scale_x: float
    scale_y: float
    edge_density_total: float
    edge_density_top: float
    edge_density_bottom: float
    coherence_mean: float
    coherence_std: float
    laplacian_sharpness: float
    detect_time_ms: float


def _auto_canny(gray: np.ndarray, sigma: float = 0.33) -> np.ndarray:
    """Median-based adaptive Canny edge detection (Otsu-stabilized for dark/bright scenes)."""
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.0)
    med = float(np.median(blurred))
    # Blend median with Otsu threshold for extreme exposure robustness
    otsu_hi, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ref = 0.5 * med + 0.5 * float(otsu_hi)
    low = int(max(15, min(120, (1.0 - sigma) * ref)))
    high = int(max(low * 2.0, min(250, (1.0 + sigma) * ref)))
    return cv2.Canny(blurred, low, high, apertureSize=3, L2gradient=True)


def _structure_tensor_coherence(gray: np.ndarray) -> tuple[float, float]:
    """Compute mean and std of gradient structure-tensor anisotropy (coherence) in <2 ms.

    Straight edges (buildings/corridors) produce coherence near 1.0; chaotic foliage,
    textures, and noise produce low coherence; flat sky produces near-zero gradient energy.
    """
    # Downsample to max 160px for ultra-fast computation (~0.4 ms)
    h, w = gray.shape[:2]
    scale = min(1.0, 160.0 / max(h, w))
    small = cv2.resize(gray, (max(16, int(w * scale)), max(16, int(h * scale))), interpolation=cv2.INTER_AREA)
    f = small.astype(np.float32) / 255.0
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)

    jxx = cv2.GaussianBlur(gx * gx, (5, 5), 1.2)
    jyy = cv2.GaussianBlur(gy * gy, (5, 5), 1.2)
    jxy = cv2.GaussianBlur(gx * gy, (5, 5), 1.2)

    trace = jxx + jyy
    diff = jxx - jyy
    disc = np.sqrt(np.maximum(0.0, diff * diff + 4.0 * jxy * jxy))
    # Coherence = (lambda1 - lambda2) / (lambda1 + lambda2 + eps)
    coh = disc / (trace + 1e-4)

    # Evaluate coherence weighted on active edge regions (top 25% gradient energy)
    thresh = float(np.percentile(trace, 75))
    mask = trace > max(thresh, 1e-5)
    if np.sum(mask) < 10:
        return 0.0, 0.0
    vals = coh[mask]
    return float(np.mean(vals)), float(np.std(vals))


def detect_lines_canny_hough(
    img_bgr: np.ndarray,
    max_dim: int = 640,
    canny_sigma: float = 0.33,
    hough_rho: float = 1.0,
    hough_theta_deg: float = 1.0,
    hough_threshold: int = 25,
    min_line_length_frac: float = 0.03,
    max_line_gap_frac: float = 0.015,
    max_segments: int = 300,
) -> LineDetectionResult:
    """Detect straight line segments via Adaptive Canny + Probabilistic Hough Transform."""
    t0 = time.perf_counter()

    orig_h, orig_w = img_bgr.shape[:2]
    scale = min(1.0, float(max_dim) / float(max(orig_h, orig_w)))
    if scale < 1.0:
        work_w = max(32, int(round(orig_w * scale)))
        work_h = max(32, int(round(orig_h * scale)))
        work_img = cv2.resize(img_bgr, (work_w, work_h), interpolation=cv2.INTER_AREA)
    else:
        work_w, work_h = orig_w, orig_h
        work_img = img_bgr

    scale_x = float(work_w) / float(orig_w)
    scale_y = float(work_h) / float(orig_h)

    gray = cv2.cvtColor(work_img, cv2.COLOR_BGR2GRAY)
    edges = _auto_canny(gray, sigma=canny_sigma)

    # Fast image-structure diagnostics
    edge_bin = (edges > 0).astype(np.float32)
    edge_density_total = float(np.mean(edge_bin))
    half_h = work_h // 2
    edge_density_top = float(np.mean(edge_bin[:half_h, :]))
    edge_density_bottom = float(np.mean(edge_bin[half_h:, :]))
    coherence_mean, coherence_std = _structure_tensor_coherence(gray)

    # Laplacian sharpness (normalized variance)
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    laplacian_sharpness = float(np.log1p(np.var(lap)))

    # Probabilistic Hough Transform
    diag = float(np.hypot(work_w, work_h))
    min_len = max(12.0, min_line_length_frac * diag)
    max_gap = max(4.0, max_line_gap_frac * diag)
    raw = cv2.HoughLinesP(
        edges,
        rho=hough_rho,
        theta=np.radians(hough_theta_deg),
        threshold=hough_threshold,
        minLineLength=min_len,
        maxLineGap=max_gap,
    )

    if raw is None or len(raw) == 0:
        segments = np.zeros((0, 4), dtype=np.float64)
        lengths = np.zeros((0,), dtype=np.float64)
        angles_rad = np.zeros((0,), dtype=np.float64)
    else:
        segments = raw.reshape(-1, 4).astype(np.float64)
        dx = segments[:, 2] - segments[:, 0]
        dy = segments[:, 3] - segments[:, 1]
        lengths = np.hypot(dx, dy)
        valid = lengths >= 8.0
        segments = segments[valid]
        lengths = lengths[valid]

        # Keep top-`max_segments` longest segments for bounded predictable latency
        if len(segments) > max_segments:
            order = np.argsort(lengths)[::-1][:max_segments]
            segments = segments[order]
            lengths = lengths[order]

        dx = segments[:, 2] - segments[:, 0]
        dy = segments[:, 3] - segments[:, 1]
        angles_rad = np.mod(np.arctan2(dy, dx), np.pi)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return LineDetectionResult(
        segments=segments,
        lengths=lengths,
        angles_rad=angles_rad,
        work_width=work_w,
        work_height=work_h,
        scale_x=scale_x,
        scale_y=scale_y,
        edge_density_total=edge_density_total,
        edge_density_top=edge_density_top,
        edge_density_bottom=edge_density_bottom,
        coherence_mean=coherence_mean,
        coherence_std=coherence_std,
        laplacian_sharpness=laplacian_sharpness,
        detect_time_ms=elapsed_ms,
    )
