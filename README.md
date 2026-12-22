# Learning When to Trust: Calibrated Failure Prediction for Vanishing-Point Camera Orientation and Horizon Estimation from a Single Image

**CS7GV1 Computer Vision Project — Framed for Real-Time Augmented Reality (AR)**  
**Authors:** Satyender Singh & Atharv Virmani · School of Computer Science and Statistics, Trinity College Dublin

Classical vanishing-point (VP) horizon & gravity estimation (Canny + Probabilistic Hough + RANSAC) runs at real-time CPU speeds (**18.3 ms/frame**, ~55 FPS) and reaches sub-degree precision on architectural scenes—actually surpassing GeoCalib (ECCV 2024) in median gravity accuracy on YorkUrbanDB (**0.75°** vs. **0.88°**). Yet it **fails silently** by 20°–60° on trees, sky, clutter, and close-ups with zero confidence warning.

We bridge fast classical geometry and robust deep calibration via:
1. **Three Principled Classical RANSAC Upgrades:** Length-Weighted MSAC, Minimal 3-Line $SO(3)$ Manhattan RANSAC, and Lie-Algebra $\mathfrak{so}(3)$ Huber-IRLS (which also yields the $3\times 3$ Fisher Information Hessian for free).
2. **Calibrated Failure Prediction & Conformal Selective Risk Control:** 45 zero-NN geometric, consensus, jackknife-stability, and Fisher-conditioning cues (<1 ms) + post-hoc Platt scaling + finite-sample Learn-Then-Test (LTT) risk guarantees.
3. **Hybrid Classical–Neural AR Gating:** Routes only risky frames to GeoCalib—or abstains cleanly in the AR HUD.

---

## Headline Measurable Claim

> **At 80% classical coverage on LaMAR2k AR smartphone frames (invoking GeoCalib on only 20% of frames), our calibrated gated system reduces mean horizon error by 55.8% compared with classical-only—recovering 80% of GeoCalib's accuracy gain—at just 21.1% of GeoCalib's CPU compute (4.7× faster; 4.0× faster on Apple M2 MPS GPU).**

![Risk-Coverage and Hybrid Accuracy-Compute Pareto Frontier](figures/fig4_risk_coverage_pareto.png)

![AR Virtual Ground-Plane and 3D Cube Placement Showcase](figures/fig6_ar_qualitative_panel.png)

---

## Key Verified Results (4,102 Real-World Images)

### 1. Classical Pipeline — YorkUrbanDB Progressive RANSAC Ablations ($n=102$)
| Variant | VP Median Err ↓ | AA@3° ↑ | AA@5° ↑ | AA@10° ↑ | Horizon AUC@0.25 ↑ | Gravity Median ↓ |
|---|---:|---:|---:|---:|---:|---:|
| V0 Baseline (Unweighted RANSAC) | 2.36° | 30.9% | 44.5% | 59.9% | 68.2% | 1.80° |
| V1 + Length-Weighted MSAC | 1.56° | 42.4% | 55.0% | 67.5% | 72.6% | 1.14° |
| V2 + Minimal 3-Line $SO(3)$ Ortho | 0.99° | 56.7% | 70.3% | 82.2% | 83.4% | 0.80° |
| **V3 + $\mathfrak{so}(3)$ Huber-IRLS (Ours)** | **0.90°** | **60.2%** | **72.5%** | **83.3%** | **84.5%** | **0.75°** |
| GeoCalib (Deep, ECCV 2024) | — | — | — | — | 90.4% | 0.88° |

### 2. Calibrated Failure Prediction, Risk Control & Cross-Dataset Generalization
- **LaMAR2k AR Test ($n=500$):** AUROC = **0.928** (vs. Line Count **0.602**), ECE = **0.039**, AURC = **0.0301** (vs. Line Count **0.1165**, Oracle **0.0188**).
- **MegaDepth2k Wild Test ($n=500$):** AUROC = **0.905**, ECE = **0.032**, AURC = **0.1552**; @80% coverage cuts horizon error by **26.4%**.
- **Zero-Shot Cross-Dataset Transfer:** MegaDepth2k → LaMAR2k achieves **0.895 AUROC** (100-shot Platt recalibration ECE = **0.027**); LaMAR2k → MegaDepth2k achieves **0.867 AUROC** (100-shot ECE = **0.047**).
- **Conformal Selective Risk Control (LTT):** 100% of finite-sample safety budgets ($\alpha \in \{5\%, 10\%, 15\%, 20\%\},\; \delta=0.05$) satisfied on held-out AR test data.
- **Uncontended Latency (Apple M2):** Classical V3 = **18.3 ms CPU** | Gate = **<0.2 ms** | GeoCalib = **1758 ms CPU** (96× slower) / **382 ms MPS GPU** (21× slower).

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
