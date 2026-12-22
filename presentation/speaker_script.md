# 12-Minute Technical Presentation Script & Examiner Q&A Guide

**Project:** *Learning When to Trust: Calibrated Failure Prediction for Vanishing-Point Camera Orientation and Horizon Estimation from a Single Image*
**Authors:** **Satyender Singh** & **Atharv Virmani** (School of Computer Science and Statistics, Trinity College Dublin)
**Total Runtime:** 12:00 minutes
**Deck:** [`presentation/presentation.pptx`](presentation.pptx) (14 slides)

---

## Pre-Slide Opening Hook — Project Introduction in Plain Words `[0:00 – 0:35]`
*(Explain the entire project in plain everyday words before stepping into the technical slides.)*

- "Good afternoon everyone. Before we dive into the equations and plots, let us explain our project in plain words in thirty seconds.
  Imagine you open an Augmented Reality app on your phone to place a virtual chair flat on the floor. To keep that chair from floating or tilting at a weird angle, the camera has to look at a single image and figure out **which way is 'up'** and **where the horizon line is**.
  The classical textbook method—finding straight edges and lines with Canny, Hough, and RANSAC—is lightning-fast on a regular CPU and super accurate inside rooms or near buildings, **but when you point the camera at trees, sky, crowds, or a close-up, it fails quietly and gives a completely wrong angle with zero warning**. Meanwhile, modern deep-learning models like GeoCalib handle trees and sky well, **but are nearly 100 times slower on a CPU**.
  So our contribution is simple: **we built a tiny, sub-millisecond model that predicts when the fast classical geometry is about to fail**. On the 80% of frames where geometry is trustworthy, we take the fast 18-millisecond classical answer; only when our model predicts failure do we switch to the deep model or flag low confidence."

---

## Slide-by-Slide Timed Script

### Slide 1 — Title Slide `[0:35 – 0:55]`
- "With that picture in mind, our project is titled *Learning When to Trust: Calibrated Failure Prediction for Vanishing-Point Camera Orientation and Horizon Estimation from a Single Image*, by Satyender Singh and Atharv Virmani."
- "We will first walk through the AR problem, the silent failure gap, our datasets, and our upgraded classical vanishing-point pipeline—and then present our 45 white-box diagnostic features, calibrated failure predictor, conformal risk guarantees, and hybrid comparison against ETH Zurich's GeoCalib."

---

### Slide 2 — Motivation: Why AR Needs Reliable "Up" `[0:55 – 1:35]`
- "Every Augmented Reality app—whether anchoring virtual furniture on a floor, leveling world-locked labels, or re-localizing after IMU drift—has to know the camera's gravity direction, or roll and pitch, directly from RGB pixels. Even a 5 to 10 degree error makes virtual objects visibly float or slice into the floor."
- "Look at the engineering trade-off on the right: our classical vanishing-point pipeline runs in **18.3 milliseconds on a CPU**—around 55 frames per second with zero GPU—and reaches **0.75° median error** on structured buildings. On the other hand, **GeoCalib (ECCV 2024)** stays robust on organic scenes, but takes **1758 milliseconds on CPU** (**96× slower**) and **382 milliseconds even on an Apple M2 GPU** (**21× slower**)."
- "Instead of paying deep-network latency on every single AR frame, we learn *when* classical geometry can be trusted."

---

### Slide 3 — The Research Gap: Silent Catastrophic Failure `[1:35 – 2:25]`
- "Why doesn't the classical method warn us when it's wrong? Because RANSAC always outputs its highest-scoring hypothesis, even on pure leaves or sky—it fails **silently**."
- "On the left of Figure 1, we plot normalized horizon error against the number of detected Hough line segments across 4,000 real images. Notice two crucial facts: first, when fewer than 30 lines are detected, error shoots up. Second—and this is critical—look at the right half of that plot: scenes with **150 to 300 detected lines still fail catastrophically** because tree branches, fences, and chaotic clutter produce hundreds of short, noisy segments. That's why gating by line count alone only gets **0.602 AUROC**."
- "On the right, look at the heavy failure tail on LaMAR2k AR phone captures: our classical median gravity error is just **1.15°**, yet the mean jumps nearly **7× higher to 7.81°** because **27.8%** of frames fail without warning."

---

### Slide 4 — Datasets & Evaluation Protocol `[2:25 – 3:05]`
- "We verified dataset downloads upfront and gave each of our **4,102 real-world images** a distinct job—with zero synthetic data."
- "**YorkUrbanDB** has 102 calibrated urban images with hand-labeled orthogonal vanishing points. Because 102 images is too small to train a failure predictor, we use YorkUrbanDB *strictly* to evaluate vanishing-point angular accuracy and out-of-distribution generalization."
- "*Horizon Lines in the Wild* requires manual lab form approval with no public direct download—though we built a drop-in HLW loader in our codebase—so we train and test on two open ETH Zurich benchmarks: **LaMAR2k** (2,000 real smartphone and HoloLens AR captures) and **MegaDepth2k** (2,000 outdoor Flickr Structure-from-Motion photos matching HLW's in-the-wild domain)."
- "We enforce a strict **50% Train / 25% Calibration / 25% Test** split with zero leakage, plus chronological and unseen-landmark split audits."

---

### Slide 5 — Classical Method: Three Principled RANSAC Upgrades `[3:05 – 4:15]`
- "Before predicting failures, we upgraded the classical Canny + Probabilistic Hough + RANSAC pipeline in four progressive stages so every change is justified and ablated:"
- "**V0 Baseline** is standard uniform 2-line RANSAC with binary inlier counts and sequential deflation."
- "**V1 (+Length-Weighted MSAC)** addresses short-segment noise: short foliage edges have angular variance proportional to $1/L_i$. We introduce length-proportional importance sampling and truncated quadratic MSAC weighted by pixel length $L_i$, using exact 2D projective midpoint-to-VP angle residuals that work seamlessly even when a vanishing point sits at infinity."
- "**V2 (+Manhattan $SO(3)$ 3-Line RANSAC)** enforces 3D orthogonality jointly: two lines define $\mathbf{v}_1$, a third defines $\mathbf{v}_2 = \mathbf{v}_1 \times \mathbf{n}_c$, and $\mathbf{v}_3 = \mathbf{v}_1 \times \mathbf{v}_2 \in SO(3)$—with zero artificial upright priors."
- "**V3 (+Spherical-Normalized $\mathfrak{so}(3)$ Huber-IRLS)** refines the winning rotation on the Lie algebra $\mathfrak{so}(3)$. Standard sphere-dot residuals shrink finite-VP gradients on telephoto lenses, so we normalize by $\|\mathbf{m}_i \times \mathbf{v}_k\|$ with a monotonic MSAC guard. And crucially, its $3\times 3$ Gauss–Newton Hessian $H = J^\top W J$ gives our failure predictor the exact **Fisher Information Matrix** of the 3D rotation for free!"

---

### Slide 6 — Classical Results: VP Accuracy & Ablations `[4:15 – 5:25]`
- "Figure 2 and our YorkUrbanDB table confirm monotonic gains at every single stage across all three benchmarks."
- "On YorkUrbanDB, median vanishing-point error drops **62%**, from **2.36°** in V0, to **1.56°** in V1, to **0.99°** in V2, down to **0.90°** in V3—while `AA@3°` nearly doubles from **30.9%** to **60.2%**."
- "Even more remarkably, look at the bottom two rows: on structured urban scenes, our **18.3 ms classical V3 achieves 0.75° median gravity error**—actually **beating GeoCalib's 0.88° median** at **96× lower CPU latency**! GeoCalib only wins on overall Horizon AUC (**90.4% vs 84.5%**) because of classical's silent failure tail. Next, we show how we predict and eliminate those failures."

---

### Slide 7 — System Architecture: Learning When to Trust `[5:25 – 6:15]`
- "Here is our end-to-end gated AR pipeline."
- "Every incoming camera frame first runs through our fast Classical V3 solver (18.3 ms on CPU). From its intermediate lines, residuals, Fisher Hessian, and 5 fast jackknife restarts, we extract **45 zero-neural-network diagnostic features** in under 1 millisecond, and score them with a calibrated ensemble failure predictor in under 0.2 milliseconds."
- "If the calibrated failure probability $\hat{p}_{\text{fail}} \le \theta$, we trust Classical V3 immediately and skip the neural network. If $\hat{p}_{\text{fail}} > \theta$, we support two AR modes: **Mode A (Selective Abstention)**—warning the user or holding IMU orientation—and **Mode B (Hybrid Fallback)**—routing only that risky frame to GeoCalib."

---

### Slide 8 — 45 Diagnostic Features & Progressive Ablation `[6:15 – 7:05]`
- "Why does our predictor catch failures that line count misses? Because our 45 features capture five white-box geometric families: (1) Line statistics including 18-bin orientation entropy—low and peaked on buildings, flat and high on trees; (2) RANSAC consensus balance and the score margin between the #1 hypothesis and the best distinct alternative; (3) **5-restart jackknife bootstrap zenith spread and $\mathfrak{so}(3)$ Fisher Hessian conditioning**; (4) Structure-tensor gradient coherence and top-vs-bottom edge density to detect open sky; and (5) roll/pitch plausibility priors."
- "Look at the progressive ablation table on the right: every single feature group monotonically boosts AUROC—rising from **0.725** with line stats alone, to **0.904** with RANSAC consensus, **0.910** with Fisher & bootstrap stability, **0.914** with scene structure, up to **0.928 AUROC** with all 45 features."

---

### Slide 9 — Failure Detection ROC & Calibration `[7:05 – 7:55]`
- "Figure 3 compares our learned predictors against heuristic gates on the held-out test set."
- "On the left, raw line count reaches only **0.602 AUROC** and inlier count gets **0.698**, whereas our standalone bootstrap-spread cue reaches **0.787** and our full Calibrated Ensemble reaches **0.928 AUROC on LaMAR2k** and **0.905 AUROC on MegaDepth2k**—cutting selective AURC by **3.9×** versus line count."
- "On the right, reliability diagrams verify that CV-regularized Platt scaling keeps predicted failure probabilities honest, achieving **0.039 ECE** on LaMAR2k, **0.032 ECE** on MegaDepth2k, and cutting overconfident PyTorch MLP calibration error by more than 60%."

---

### Slide 10 — Centerpiece Headline Result: Risk–Coverage & Pareto `[7:55 – 9:10]`
- "Slide 10 proves our central measurable claim in one picture across both LaMAR2k AR phone captures (top) and MegaDepth2k outdoor scenes (bottom)."
- "On the left, the **Risk–Coverage curve** shows selective horizon error as coverage varies from 10% to 100%. Our calibrated gate (solid red) slashes error far below line-count and inlier heuristics and closely tracks the theoretical **Oracle lower bound**."
- "On the right is the **Hybrid Accuracy vs. Compute Pareto frontier**. Look at the star operating point at **80% classical coverage** on LaMAR2k—where GeoCalib is called on only **20% of frames**: our gated system reduces mean horizon error by **55.8%** compared with classical-only, **recovering 80% of GeoCalib's total accuracy gain**, at just **21.1% of GeoCalib's CPU compute** (**4.7× faster**, and **4.0× faster** on Apple M2 GPU)!"

---

### Slide 11 — Cross-Dataset Generalization & Conformal Safety `[9:10 – 10:05]`
- "Next, does our predictor generalize across completely different cameras and datasets without memorizing scenes? Figure 5 proves it does."
- "Panel (a) shows top permutation importances—led by hypothesis score margin, vertical VP support, normal-matrix conditioning, and orientation entropy."
- "Panel (b) and the table report **strict zero-shot cross-dataset transfer**: a predictor trained purely on internet Flickr photos (MegaDepth2k) achieves **0.895 zero-shot AUROC** on LaMAR2k AR phone frames, while LaMAR→MegaDepth achieves **0.867** and LaMAR→YorkUrban achieves **0.858 AUROC**! Furthermore, strict chronological trajectory blocking on LaMAR2k achieves **0.936 AUROC** and unseen-landmark splitting on MegaDepth2k achieves **0.925 AUROC**—ruling out any sequence memorization. And just 100 target images of 2-parameter Platt recalibration bring cross-domain ECE down to **0.027**."
- "Finally, Panel (c) demonstrates **Learn-Then-Test Conformal Selective Risk Control**: across all four target risk budgets $\alpha \in \{5\%, 10\%, 15\%, 20\%\}$, 100% of held-out test failure rates stay strictly below $\alpha$."

---

### Slide 12 — Honest Comparison with GeoCalib `[10:05 – 10:50]`
- "We also want to present a completely honest comparison with GeoCalib."
- "GeoCalib clearly wins when compute is unconstrained on pure foliage or sky, and on uncalibrated internet photos where camera focal length $K$ is completely unknown—because GeoCalib jointly predicts vertical field of view."
- "Where our calibrated hybrid wins is **real-time mobile AR**, where ARKit and ARCore already supply camera intrinsics $K$ and thermal budgets forbid running deep optimization at 30–60 FPS. At 70–80% coverage, our gated pipeline cuts mean gravity error to **3.06°** at **3–5× lower latency**, and adding a second-stage 5% abstention using GeoCalib's own uncertainty drops horizon error even further to **0.0483**."

---

### Slide 13 — Qualitative AR Showcase `[10:50 – 11:30]`
- "Figure 6 shows what these numbers actually look like inside an AR app by projecting a 3D floor grid and virtual cube onto held-out test frames. In Row 1, our gate sees strong indoor corridor geometry (221 lines, $\hat{p}_{\text{fail}} = 0.00$), trusts Classical V3, skips GeoCalib, and places the green AR cube dead-level ($0.6^\circ$ error) in 18 milliseconds."
- "In Rows 2 and 3—a diagonal staircase hall on LaMAR2k (127 lines) and the Florence Duomo dome on MegaDepth2k (300 lines)—Classical V3 fails silently by $27.0^\circ$ and $25.9^\circ$, tilting the red cube violently off the floor. Our gate immediately flags high failure probability ($0.72$ and $0.91$) and triggers GeoCalib, snapping the cyan virtual cube flat onto the true ground plane ($0.3^\circ$ and $0.7^\circ$ error)."

---

### Slide 14 — Limitations & Conclusions `[11:30 – 12:00]`
- "To note our limitations honestly: zenith disambiguation assumes camera roll within $\pm 45^\circ$, unknown intrinsics hurt classical accuracy without OS camera-API $K$, and extending our per-frame gate into a temporal AR IMU filter is a natural next step."
- "In conclusion, we upgraded classical VP estimation by 62% on YorkUrbanDB (0.90°), built a sub-millisecond white-box calibrated failure gate reaching 0.928 AUROC with finite-sample conformal guarantees, and recovered 80% of GeoCalib's accuracy gain on real AR frames at nearly 5× faster CPU speed. Thank you—we'd love to take your questions!"

---

## Anticipated Examiner Q&A Cheat-Sheet (8 High-Yield Questions)

1. **Q: Why did you use MegaDepth2k + LaMAR2k instead of Horizon Lines in the Wild (HLW)?**
   - *A:* Checking download availability upfront revealed HLW requires manual lab form approval from WashU with no public direct link. MegaDepth2k (2,000 outdoor Flickr SfM photos) matches HLW's exact SfM-derived in-the-wild distribution, while LaMAR2k (2,000 real AR phone captures) aligns directly with our AR framing—and we still provide a drop-in HLW CSV loader (`src/datasets/hlw.py`) so the exact same pipeline runs on HLW out of the box.

2. **Q: Doesn't giving Classical V3 ground-truth intrinsics $K$ give it an unfair advantage over GeoCalib?**
   - *A:* Great question—we explicitly evaluate **both** regimes! In mobile AR (ARKit/ARCore), exact factory-calibrated intrinsics $K$ are provided by the OS camera API on every frame, so Known-$K$ reflects real AR deployment (and we also give GeoCalib Known-$K$ for horizon projection so the comparison is fair). For pure uncalibrated single images without EXIF, we also evaluated uncalibrated Prior-$K$ ($f = \max(W,H)$) in Table 1 and verified our failure gate still achieves **0.871 AUROC** on LaMAR2k even without $K$.

3. **Q: Why not just use GeoCalib's own internal `gravity_uncertainty` instead of running classical first?**
   - *A:* GeoCalib only outputs `gravity_uncertainty` *after* paying 100% of the deep neural network + Levenberg–Marquardt compute cost (1758 ms CPU / 382 ms GPU). Our failure predictor runs on classical outputs in **<1.2 ms** *before* deciding whether GeoCalib is needed at all, saving ~75–80% of deep compute!

4. **Q: Why is the Classical V3 failure rate 27.8% on LaMAR2k but 67.5% on MegaDepth2k?**
   - *A:* Two physical reasons: (1) MegaDepth2k includes many outdoor landmarks surrounded by trees, sky, statues, and crowds with weak Manhattan structure; (2) MegaDepth2k includes narrow-FoV telephoto zoom lenses (`vFoV ~ 20°–35°`), where even a modest $4.5^\circ$ pitch error shifts the horizon by $f\tan(4.5^\circ)/H \approx 16\%$ of image height! Notice our gate adapts seamlessly to both regimes (0.928 and 0.905 AUROC).

5. **Q: How does your bootstrap stability feature work, and what is its latency overhead?**
   - *A:* We run 4 lightweight jackknife restarts on random 80% subsets of detected Hough segments (using 1/4 the RANSAC iterations and 4 IRLS steps) and measure the mean/max/std pairwise angular spread of the resulting zenith vectors. On clean architecture, all subsamples lock onto the exact same frame (<0.5° spread); on foliage/clutter they scatter >15°. Total classical latency increases modestly from 11.3 ms to 18.3 ms—still ~96× faster than GeoCalib CPU.

6. **Q: Why did zero-shot ECE rise under cross-dataset transfer, and how did you fix it?**
   - *A:* Ranking quality (`AUROC`) transfers strongly zero-shot (0.895 MegaDepth→LaMAR) because geometric cues are universal, but **base failure rates** differ sharply between domains (67.5% on MegaDepth vs. 27.8% on LaMAR). Platt scaling has only 2 scalar parameters (slope + intercept), so refitting *only* those 2 parameters on 100 target calibration images—keeping the entire predictor frozen—immediately corrects base-rate shift and restores ECE to **0.027**.

7. **Q: What exactly does your Conformal Selective Risk Control (Learn-Then-Test) guarantee?**
   - *A:* Unlike ad-hoc probability thresholds, LTT makes zero parametric distributional assumptions (only exchangeability of calibration and test frames). Using Bonferroni-corrected exact Clopper–Pearson binomial upper bounds on the calibration set, it selects $\theta^*$ such that with probability $\ge 1 - \delta$ (95%), the selective failure rate on unseen accepted AR frames will not exceed user tolerance $\alpha$. Every single test budget ($5\%, 10\%, 15\%, 20\%$) satisfied its guarantee empirically.

8. **Q: Could you replace Canny + Hough with LSD or a neural line detector like HAWP/LETR?**
   - *A:* Yes, our modular `LineDetectionResult` interface makes swapping detectors trivial. We deliberately built on Canny + Probabilistic Hough to stay strictly classical, ultra-fast (<5 ms edge/line stage), and faithful to the project scope; neural line detectors (LETR/HAWP) would erode the compute advantage over GeoCalib!
