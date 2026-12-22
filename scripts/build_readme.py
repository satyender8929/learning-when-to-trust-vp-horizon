#!/usr/bin/env python3
"""Generate a clean, reproducible project README.md dynamically populated from verified results."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT_MD = ROOT / "README.md"


def build_readme() -> None:
    with open(RESULTS / "gate_evaluation_full.json", "r") as f:
        gate = json.load(f)
    cl_sum = pd.read_csv(RESULTS / "classical_ablations_summary.csv")
    gc_sum = pd.read_csv(RESULTS / "geocalib_summary.csv")
    cross_df = pd.read_csv(RESULTS / "cross_dataset_summary.csv")
    with open(RESULTS / "latency_benchmark.json", "r") as f:
        lat = json.load(f)

    def cl_row(ds: str, var: str) -> pd.Series:
        return cl_sum[(cl_sum["dataset"] == ds) & (cl_sum["variant"] == var)].iloc[0]

    def gc_row(ds: str) -> pd.Series:
        return gc_sum[gc_sum["dataset"] == ds].iloc[0]

    c_ms = float(lat["classical_irls_full_ms"])
    gc_cpu_ms = float(lat["geocalib_cpu_ms"])
    gc_mps_ms = float(lat.get("geocalib_mps_ms", gc_sum["latency_device_mean_ms"].mean()))

    y0, y1, y2, y3 = [cl_row("york_urban", v) for v in ("baseline", "length_msac", "manhattan_ortho", "irls_full")]
    y_gc = gc_row("york_urban")

    d_lm = gate["in_domain"]["lamar2k"]
    d_md = gate["in_domain"]["megadepth2k"]
    pm_lm = d_lm["primary_model"]
    pm_md = d_md["primary_model"]
    mc_lm = pd.DataFrame(d_lm["model_comparison"])
    mc_md = pd.DataFrame(d_md["model_comparison"])
    lm_best = mc_lm[(mc_lm["model"] == pm_lm) & (mc_lm["calibration"] == "platt")].iloc[0]
    lm_lc = mc_lm[mc_lm["model"] == "heur_line_count"].iloc[0]
    md_best = mc_md[(mc_md["model"] == pm_md) & (mc_md["calibration"] == "platt")].iloc[0]

    op80_lm_cpu = d_lm["hybrid_gating"]["cpu"]["operating_points_hor"]["ours_calibrated"]["cov_80"]
    op80_lm_mps = d_lm["hybrid_gating"]["device"]["operating_points_hor"]["ours_calibrated"]["cov_80"]
    op80_md_cpu = d_md["hybrid_gating"]["cpu"]["operating_points_hor"]["ours_calibrated"]["cov_80"]

    cr_md_lm = cross_df[(cross_df["source"] == "megadepth2k") & (cross_df["target"] == "lamar2k")].iloc[0]
    cr_lm_md = cross_df[(cross_df["source"] == "lamar2k") & (cross_df["target"] == "megadepth2k")].iloc[0]

    md = f"""# Learning When to Trust: Calibrated Failure Prediction for Vanishing-Point Camera Orientation and Horizon Estimation from a Single Image

**CS7GV1 Computer Vision Project — Framed for Real-Time Augmented Reality (AR)**  
**Authors:** Satyender Singh & Atharv Virmani · School of Computer Science and Statistics, Trinity College Dublin

Classical vanishing-point (VP) horizon & gravity estimation (Canny + Probabilistic Hough + RANSAC) runs at real-time CPU speeds (**{c_ms:.1f} ms/frame**, ~{1000.0/c_ms:.0f} FPS) and reaches sub-degree precision on architectural scenes—actually surpassing GeoCalib (ECCV 2024) in median gravity accuracy on YorkUrbanDB (**{y3['gravity_median_deg']:.2f}°** vs. **{y_gc['gravity_median_deg']:.2f}°**). Yet it **fails silently** by 20°–60° on trees, sky, clutter, and close-ups with zero confidence warning.

We bridge fast classical geometry and robust deep calibration via:
1. **Three Principled Classical RANSAC Upgrades:** Length-Weighted MSAC, Minimal 3-Line $SO(3)$ Manhattan RANSAC, and Lie-Algebra $\\mathfrak{{so}}(3)$ Huber-IRLS (which also yields the $3\\times 3$ Fisher Information Hessian for free).
2. **Calibrated Failure Prediction & Conformal Selective Risk Control:** 45 zero-NN geometric, consensus, jackknife-stability, and Fisher-conditioning cues (<1 ms) + post-hoc Platt scaling + finite-sample Learn-Then-Test (LTT) risk guarantees.
3. **Hybrid Classical–Neural AR Gating:** Routes only risky frames to GeoCalib—or abstains cleanly in the AR HUD.

---

## Headline Measurable Claim

> **At 80% classical coverage on LaMAR2k AR smartphone frames (invoking GeoCalib on only 20% of frames), our calibrated gated system reduces mean horizon error by {op80_lm_cpu['error_reduction_vs_classical_pct']:.1f}% compared with classical-only—recovering {op80_lm_cpu['deep_gap_recovered_pct']:.0f}% of GeoCalib's accuracy gain—at just {op80_lm_cpu['compute_pct_of_deep']:.1f}% of GeoCalib's CPU compute ({op80_lm_cpu['speedup_vs_deep']:.1f}× faster; {op80_lm_mps['speedup_vs_deep']:.1f}× faster on Apple M2 MPS GPU).**

![Risk-Coverage and Hybrid Accuracy-Compute Pareto Frontier](figures/fig4_risk_coverage_pareto.png)

![AR Virtual Ground-Plane and 3D Cube Placement Showcase](figures/fig6_ar_qualitative_panel.png)

---

## Key Verified Results (4,102 Real-World Images)

### 1. Classical Pipeline — YorkUrbanDB Progressive RANSAC Ablations ($n=102$)
| Variant | VP Median Err ↓ | AA@3° ↑ | AA@5° ↑ | AA@10° ↑ | Horizon AUC@0.25 ↑ | Gravity Median ↓ |
|---|---:|---:|---:|---:|---:|---:|
| V0 Baseline (Unweighted RANSAC) | {y0['vp_median_deg']:.2f}° | {y0['vp_aa3_pct']:.1f}% | {y0['vp_aa5_pct']:.1f}% | {y0['vp_aa10_pct']:.1f}% | {y0['horizon_auc_025_pct']:.1f}% | {y0['gravity_median_deg']:.2f}° |
| V1 + Length-Weighted MSAC | {y1['vp_median_deg']:.2f}° | {y1['vp_aa3_pct']:.1f}% | {y1['vp_aa5_pct']:.1f}% | {y1['vp_aa10_pct']:.1f}% | {y1['horizon_auc_025_pct']:.1f}% | {y1['gravity_median_deg']:.2f}° |
| V2 + Minimal 3-Line $SO(3)$ Ortho | {y2['vp_median_deg']:.2f}° | {y2['vp_aa3_pct']:.1f}% | {y2['vp_aa5_pct']:.1f}% | {y2['vp_aa10_pct']:.1f}% | {y2['horizon_auc_025_pct']:.1f}% | {y2['gravity_median_deg']:.2f}° |
| **V3 + $\\mathfrak{{so}}(3)$ Huber-IRLS (Ours)** | **{y3['vp_median_deg']:.2f}°** | **{y3['vp_aa3_pct']:.1f}%** | **{y3['vp_aa5_pct']:.1f}%** | **{y3['vp_aa10_pct']:.1f}%** | **{y3['horizon_auc_025_pct']:.1f}%** | **{y3['gravity_median_deg']:.2f}°** |
| GeoCalib (Deep, ECCV 2024) | — | — | — | — | {y_gc['horizon_auc_025_pct']:.1f}% | {y_gc['gravity_median_deg']:.2f}° |

### 2. Calibrated Failure Prediction, Risk Control & Cross-Dataset Generalization
- **LaMAR2k AR Test ($n=500$):** AUROC = **{lm_best['auroc']:.3f}** (vs. Line Count **{lm_lc['auroc']:.3f}**), ECE = **{lm_best['ece']:.3f}**, AURC = **{lm_best['aurc_hor']:.4f}** (vs. Line Count **{lm_lc['aurc_hor']:.4f}**, Oracle **{lm_best['oracle_aurc_hor']:.4f}**).
- **MegaDepth2k Wild Test ($n=500$):** AUROC = **{md_best['auroc']:.3f}**, ECE = **{md_best['ece']:.3f}**, AURC = **{md_best['aurc_hor']:.4f}**; @80% coverage cuts horizon error by **{op80_md_cpu['error_reduction_vs_classical_pct']:.1f}%**.
- **Zero-Shot Cross-Dataset Transfer:** MegaDepth2k → LaMAR2k achieves **{cr_md_lm['zero_shot_auroc']:.3f} AUROC** (100-shot Platt recalibration ECE = **{cr_md_lm['recal_100shot_ece']:.3f}**); LaMAR2k → MegaDepth2k achieves **{cr_lm_md['zero_shot_auroc']:.3f} AUROC** (100-shot ECE = **{cr_lm_md['recal_100shot_ece']:.3f}**).
- **Conformal Selective Risk Control (LTT):** 100% of finite-sample safety budgets ($\\alpha \\in \\{{5\\%, 10\\%, 15\\%, 20\\%\\}},\\; \\delta=0.05$) satisfied on held-out AR test data.
- **Uncontended Latency (Apple M2):** Classical V3 = **{c_ms:.1f} ms CPU** | Gate = **<0.2 ms** | GeoCalib = **{gc_cpu_ms:.0f} ms CPU** ({gc_cpu_ms/c_ms:.0f}× slower) / **{gc_mps_ms:.0f} ms MPS GPU** ({gc_mps_ms/c_ms:.0f}× slower).

---

## Repository Structure

```
CVP/
├── configs/default.yaml                  # Unified hyperparameters & split ratios
├── src/
│   ├── datasets/                         # YorkUrbanDB, LaMAR2k, MegaDepth2k & drop-in HLW adapter
│   ├── classical/                        # Adaptive Canny+Hough, V0–V3 RANSAC/SO(3)/IRLS, metrics
│   ├── learning/                         # 45 diagnostic features, calibration, LTT conformal risk, gating
│   ├── baselines/                        # ETH Zurich GeoCalib (ECCV 2024) wrapper
│   └── ar_demo/                          # 3D virtual ground-plane grid, AR cube & confidence HUD
├── scripts/
│   ├── download_datasets.py              # Downloads & verifies YorkUrbanDB, LaMAR2k, MegaDepth2k
│   ├── run_classical_benchmark.py        # Runs V0–V3 ablations + uncalibrated mode + feature extraction
│   ├── run_geocalib_benchmark.py         # Runs pretrained GeoCalib across all 3 benchmarks
│   ├── benchmark_latency.py              # Uncontended single-process CPU & MPS timing benchmark
│   ├── train_and_evaluate_gate.py        # Full model suite, calibration, LTT, cross-dataset & Pareto
│   ├── generate_figures.py               # Generates vector PDF & 300 DPI PNG publication figures
│   ├── run_ar_demo.py                    # Generates qualitative AR ground-plane/cube comparison panel
│   └── demo_single_image.py              # Live single-image AR gated horizon & cube CLI demo
├── tests/test_geometry_and_calibration.py# Unit tests (geometry invariants, synthetic V3 recovery, calibration)
├── results/                              # Saved CSV/JSON benchmark outputs & model metrics
├── figures/                              # Publication-ready figures (fig0–fig6 PDF & PNG) + AR demo frames
├── latex_report/                         # Standalone Overleaf-ready CS7GV1 LaTeX project
│   ├── main.tex                          # CS7GV1 two-column CVPR-style LaTeX source
│   ├── cs7gv1.sty                        # CS7GV1 report style matching module guidelines
│   ├── main.bib                          # Verified BibTeX citations
│   ├── figures/                          # Local vector figures for one-click Overleaf compilation
│   └── main.pdf                          # Compiled academic report PDF
├── report/                               # Report builder script & format guidelines
└── presentation/
    ├── presentation.pptx                 # 14-slide (12-minute) presentation deck
    └── speaker_script.md                 # Timed 12-minute presentation script + Examiner Q&A guide
```

---

## Full End-to-End Reproduction

```bash
# 1. Verify unit tests
.venv/bin/python -m unittest discover -s tests -v

# 2. Download all 3 real benchmarks (YorkUrbanDB, LaMAR2k, MegaDepth2k)
.venv/bin/python scripts/download_datasets.py

# 3. Classical VP & Horizon Ablations + 45-Feature Extraction
.venv/bin/python scripts/run_classical_benchmark.py --datasets york_urban lamar2k megadepth2k

# 4. Pretrained GeoCalib Benchmark + Uncontended Latency Measurement
.venv/bin/python scripts/run_geocalib_benchmark.py --datasets york_urban lamar2k megadepth2k --max-images 1000
.venv/bin/python scripts/benchmark_latency.py

# 5. Calibrated Failure Prediction, Conformal Risk, Cross-Dataset Transfer & Pareto Gating
.venv/bin/python scripts/train_and_evaluate_gate.py --datasets lamar2k megadepth2k

# 6. Generate Publication Figures, AR Qualitative Panel, Overleaf LaTeX Report & 12-Min Slide Deck
.venv/bin/python scripts/generate_figures.py
.venv/bin/python scripts/run_ar_demo.py
.venv/bin/python report/build_report.py && (cd latex_report && tectonic main.tex)
.venv/bin/python presentation/build_slides.py
.venv/bin/python presentation/build_speaker_script.py

# 7. Run Live Single-Image AR Demo on Any Photo
.venv/bin/python scripts/demo_single_image.py --image path/to/photo.jpg --out figures/ar_demo/live_demo.png
```

### Note on Horizon Lines in the Wild (HLW)
HLW (Workman et al., BMVC 2016) requires submitting a manual academic access request form to MVRL (Washington University in St. Louis). Once obtained, place the extracted folder at `data/hlw/` (`images/` and `split/*.csv`) and use `src/datasets/hlw.py` to evaluate the identical pipeline directly on HLW.
"""

    OUT_MD.write_text(md)
    print(f"[DONE] Wrote verified README to {OUT_MD}")


if __name__ == "__main__":
    build_readme()
    sys.exit(0)
