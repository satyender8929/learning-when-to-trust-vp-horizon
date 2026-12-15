"""AR Ground-Plane Grid, 3D Virtual Object Placement, and Confidence HUD Renderer.

Demonstrates the real-world AR consequence of classical VP failure vs calibrated gating:
  - Uses the estimated zenith/up vector u_hat and intrinsics K to construct a gravity-aligned
    world frame resting on a virtual horizontal floor plane below the camera.
  - Projects a perspective AR floor grid + a 3D wireframe/shaded AR cube resting flat on the floor.
  - Draws the horizon line and an AR trust/fallback status HUD banner.
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

from ..classical.geometry import horizon_line_endpoints, normalize_vec


def _build_world_to_cam_basis(up_vec: np.ndarray) -> np.ndarray:
    """Build an orthonormal camera-space world frame [right, up, forward_level] from zenith vector."""
    u = normalize_vec(up_vec)
    if u[1] > 0:
        u = -u
    # Camera forward [0, 0, 1] projected onto horizontal plane perpendicular to u
    cam_fwd = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    fwd = cam_fwd - np.dot(cam_fwd, u) * u
    if np.linalg.norm(fwd) < 1e-4:
        fwd = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        fwd = fwd - np.dot(fwd, u) * u
    fwd = normalize_vec(fwd)
    # Right = cross(up, fwd) in OpenCV (+x right, -y up, +z fwd -> cross([0,-1,0], [0,0,1]) = [-1,0,0], so cross(fwd, up) = [+1,0,0])
    right = normalize_vec(np.cross(fwd, u))
    return np.stack([right, u, fwd], axis=1)  # columns are world X(right), Y(up), Z(fwd) in cam coords


def _project_points(pts_world: np.ndarray, basis: np.ndarray, origin_cam: np.ndarray, K: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Project (N, 3) world points into image pixels using camera basis and translation."""
    pts_cam = (basis @ pts_world.T).T + origin_cam[None, :]
    valid = pts_cam[:, 2] > 0.15
    proj = (K @ pts_cam.T).T
    uv = proj[:, :2] / np.maximum(proj[:, 2:3], 1e-6)
    return uv, valid


def draw_horizon_line(
    canvas: np.ndarray,
    up_vec: np.ndarray,
    K: np.ndarray,
    color: Tuple[int, int, int],
    thickness: int = 2,
    dashed: bool = False,
) -> None:
    """Draw the horizon line corresponding to `up_vec` onto `canvas`."""
    h, w = canvas.shape[:2]
    yl, yr, ok = horizon_line_endpoints(up_vec, K, w, h)
    if not ok or not np.isfinite(yl) or not np.isfinite(yr):
        return
    p1 = (0, int(round(yl)))
    p2 = (w - 1, int(round(yr)))
    if not dashed:
        cv2.line(canvas, p1, p2, color, thickness, cv2.LINE_AA)
    else:
        n_seg = 24
        for i in range(0, n_seg, 2):
            t0 = i / n_seg
            t1 = min(1.0, (i + 1) / n_seg)
            a = (int(round(t0 * (w - 1))), int(round(yl + t0 * (yr - yl))))
            b = (int(round(t1 * (w - 1))), int(round(yl + t1 * (yr - yl))))
            cv2.line(canvas, a, b, color, thickness, cv2.LINE_AA)


def render_ar_scene(
    img_bgr: np.ndarray,
    up_est: np.ndarray,
    K: np.ndarray,
    up_gt: Optional[np.ndarray] = None,
    segments: Optional[np.ndarray] = None,
    status_label: str = "AR LEVEL",
    subtitle: str = "",
    accent_bgr: Tuple[int, int, int] = (40, 210, 120),
    show_cube: bool = True,
    show_grid: bool = True,
) -> np.ndarray:
    """Render AR horizon, gravity-aligned floor grid, 3D virtual cube, and HUD onto an image."""
    out = img_bgr.copy()
    h, w = out.shape[:2]
    scale = max(0.7, min(w, h) / 640.0)

    # Optionally overlay faint detected Hough segments
    if segments is not None and len(segments) > 0:
        seg_overlay = out.copy()
        for s in segments[:120]:
            cv2.line(
                seg_overlay,
                (int(round(s[0])), int(round(s[1]))),
                (int(round(s[2])), int(round(s[3]))),
                (255, 220, 110),
                max(1, int(round(scale))),
                cv2.LINE_AA,
            )
        out = cv2.addWeighted(seg_overlay, 0.35, out, 0.65, 0.0)

    # Construct gravity-aligned virtual floor 1.4m below camera, centered 4.0m ahead
    basis = _build_world_to_cam_basis(up_est)
    # Place floor anchor straight along camera optical center projected onto horizontal plane
    # Camera is at y = +1.4m above floor => floor origin in cam coords is -1.4 * up + 4.0 * fwd
    floor_origin = -1.4 * basis[:, 1] + 4.2 * basis[:, 2]

    if show_grid:
        grid_overlay = out.copy()
        grid_vals = np.linspace(-2.0, 2.0, 9)
        for gv in grid_vals:
            # Lines parallel to Z
            pts_z = np.array([[gv, 0.0, -1.6], [gv, 0.0, 2.4]], dtype=np.float64)
            uv, ok = _project_points(pts_z, basis, floor_origin, K)
            if np.all(ok):
                cv2.line(
                    grid_overlay,
                    tuple(np.round(uv[0]).astype(int)),
                    tuple(np.round(uv[1]).astype(int)),
                    accent_bgr,
                    max(1, int(round(1.5 * scale))),
                    cv2.LINE_AA,
                )
            # Lines parallel to X
            pts_x = np.array([[-2.0, 0.0, gv * 0.8 + 0.4], [2.0, 0.0, gv * 0.8 + 0.4]], dtype=np.float64)
            uv, ok = _project_points(pts_x, basis, floor_origin, K)
            if np.all(ok):
                cv2.line(
                    grid_overlay,
                    tuple(np.round(uv[0]).astype(int)),
                    tuple(np.round(uv[1]).astype(int)),
                    accent_bgr,
                    max(1, int(round(1.5 * scale))),
                    cv2.LINE_AA,
                )
        out = cv2.addWeighted(grid_overlay, 0.55, out, 0.45, 0.0)

    if show_cube:
        # 3D AR Cube resting flat on the virtual gravity-aligned floor (side = 0.75m)
        s = 0.38
        h_c = 0.76
        verts = np.array(
            [
                [-s, 0.0, -s],
                [s, 0.0, -s],
                [s, 0.0, s],
                [-s, 0.0, s],
                [-s, h_c, -s],
                [s, h_c, -s],
                [s, h_c, s],
                [-s, h_c, s],
            ],
            dtype=np.float64,
        )
        uv, ok = _project_points(verts, basis, floor_origin, K)
        if np.all(ok):
            pts = np.round(uv).astype(int)
            # Semi-transparent top & front face fill
            cube_fill = out.copy()
            top_face = pts[[4, 5, 6, 7]].reshape(-1, 1, 2)
            front_face = pts[[0, 1, 5, 4]].reshape(-1, 1, 2)
            cv2.fillConvexPoly(cube_fill, top_face, accent_bgr)
            cv2.fillConvexPoly(cube_fill, front_face, tuple(int(c * 0.75) for c in accent_bgr))
            out = cv2.addWeighted(cube_fill, 0.35, out, 0.65, 0.0)

            edges = [
                (0, 1), (1, 2), (2, 3), (3, 0),
                (4, 5), (5, 6), (6, 7), (7, 4),
                (0, 4), (1, 5), (2, 6), (3, 7),
            ]
            for a, b in edges:
                cv2.line(out, tuple(pts[a]), tuple(pts[b]), accent_bgr, max(2, int(round(2.4 * scale))), cv2.LINE_AA)

            # Vertical "UP" gravity arrow rising from top of cube
            arrow_pts = np.array([[0.0, h_c, 0.0], [0.0, h_c + 0.55, 0.0]], dtype=np.float64)
            auv, aok = _project_points(arrow_pts, basis, floor_origin, K)
            if np.all(aok):
                cv2.arrowedLine(
                    out,
                    tuple(np.round(auv[0]).astype(int)),
                    tuple(np.round(auv[1]).astype(int)),
                    (255, 255, 255),
                    max(2, int(round(2.5 * scale))),
                    cv2.LINE_AA,
                    tipLength=0.28,
                )

    # Draw GT horizon (dashed bright green) and predicted horizon (solid accent color)
    if up_gt is not None:
        draw_horizon_line(out, up_gt, K, color=(80, 255, 80), thickness=max(2, int(round(2.2 * scale))), dashed=True)
    draw_horizon_line(out, up_est, K, color=accent_bgr, thickness=max(2, int(round(2.6 * scale))), dashed=False)

    # Draw clean translucent top AR HUD banner
    bar_h = int(round(58 * scale))
    hud = out.copy()
    cv2.rectangle(hud, (0, 0), (w, bar_h), (18, 22, 30), -1)
    out = cv2.addWeighted(hud, 0.78, out, 0.22, 0.0)
    cv2.rectangle(out, (0, 0), (int(round(8 * scale)), bar_h), accent_bgr, -1)

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(
        out,
        status_label,
        (int(round(18 * scale)), int(round(24 * scale))),
        font,
        0.62 * scale,
        accent_bgr,
        max(1, int(round(2 * scale))),
        cv2.LINE_AA,
    )
    if subtitle:
        cv2.putText(
            out,
            subtitle,
            (int(round(18 * scale)), int(round(46 * scale))),
            font,
            0.46 * scale,
            (230, 235, 240),
            max(1, int(round(1.3 * scale))),
            cv2.LINE_AA,
        )
    return out
