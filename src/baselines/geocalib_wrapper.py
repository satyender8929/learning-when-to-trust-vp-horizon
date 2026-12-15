"""Wrapper around ETH Zurich GeoCalib (Veicht et al., ECCV 2024) for honest benchmarking and gated fallback."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch

from ..datasets.schema import roll_pitch_deg_to_up_vector


@dataclass
class GeoCalibPrediction:
    """Standardized GeoCalib single-image prediction & timing."""

    up_pred: np.ndarray
    roll_pred_deg: float
    pitch_pred_deg: float
    vfov_pred_deg: float
    K_pred: np.ndarray
    gravity_uncertainty: float
    focal_uncertainty: float
    latency_ms: float


class GeoCalibRunner:
    """Manages pretrained GeoCalib model loading and canonical inference."""

    def __init__(self, weights: str = "pinhole", device: str = "auto") -> None:
        from geocalib import GeoCalib

        if device == "auto":
            if torch.cuda.is_available():
                self.device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        else:
            self.device = device

        self.weights = weights
        self.model = GeoCalib(weights=weights).to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def predict_image_path(self, image_path: Path, max_dim: Optional[int] = None) -> GeoCalibPrediction:
        """Run GeoCalib on an image file and convert output to our canonical OpenCV convention."""
        img_bgr = cv2.imread(str(image_path))
        if img_bgr is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")
        return self.predict_bgr(img_bgr, max_dim=max_dim)

    @torch.inference_mode()
    def predict_bgr(self, img_bgr: np.ndarray, max_dim: Optional[int] = None) -> GeoCalibPrediction:
        orig_h, orig_w = img_bgr.shape[:2]
        if max_dim is not None and max(orig_h, orig_w) > max_dim:
            scale = float(max_dim) / float(max(orig_h, orig_w))
            w = max(32, int(round(orig_w * scale)))
            h = max(32, int(round(orig_h * scale)))
            img_work = cv2.resize(img_bgr, (w, h), interpolation=cv2.INTER_AREA)
        else:
            img_work = img_bgr
            h, w = orig_h, orig_w

        img_rgb = cv2.cvtColor(img_work, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 255.0
        tensor = tensor.to(self.device)

        if self.device == "mps":
            torch.mps.synchronize()
        elif self.device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        res = self.model.calibrate(tensor)

        if self.device == "mps":
            torch.mps.synchronize()
        elif self.device == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        grav = res["gravity"]
        cam = res["camera"]

        # Extract roll & pitch (radians -> degrees) directly from GeoCalib's Gravity object
        rp = grav.rp.detach().cpu().numpy().reshape(-1)
        roll_deg = float(np.degrees(rp[0]))
        pitch_deg = float(np.degrees(rp[1]))
        up_pred = roll_pitch_deg_to_up_vector(roll_deg, pitch_deg)

        # Extract predicted focal length & scale back to original image resolution
        vfov_rad = float(cam.vfov.detach().cpu().numpy().reshape(-1)[0])
        vfov_deg = float(np.degrees(vfov_rad))
        f_orig = (float(orig_h) / 2.0) / np.tan(max(vfov_rad, 1e-4) / 2.0)
        K_pred = np.array(
            [[f_orig, 0.0, orig_w / 2.0], [0.0, f_orig, orig_h / 2.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

        # Extract internal GeoCalib uncertainties if returned
        g_unc = float(res["gravity_uncertainty"].detach().cpu().numpy().reshape(-1)[0]) if "gravity_uncertainty" in res else float("nan")
        f_unc = float(res["focal_uncertainty"].detach().cpu().numpy().reshape(-1)[0]) if "focal_uncertainty" in res else float("nan")

        return GeoCalibPrediction(
            up_pred=up_pred,
            roll_pred_deg=roll_deg,
            pitch_pred_deg=pitch_deg,
            vfov_pred_deg=vfov_deg,
            K_pred=K_pred,
            gravity_uncertainty=g_unc,
            focal_uncertainty=f_unc,
            latency_ms=elapsed_ms,
        )
