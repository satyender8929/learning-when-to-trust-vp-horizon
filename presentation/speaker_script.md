# 12-Minute Technical Presentation Script & Examiner Q&A Guide

**Project:** *Learning When to Trust: Calibrated Failure Prediction for Vanishing-Point Camera Orientation and Horizon Estimation from a Single Image*
**Total Runtime:** 12:00 minutes (Person A: ~5:30 min | Person B: ~5:40 min | Joint Intro & Close: ~0:50 min)
**Deck:** [`presentation/presentation.pptx`](presentation.pptx) (14 slides)

---

## Slide-by-Slide Timed Script

### Slide 1 — Title Slide `[0:00 – 0:30 | Both]`
- **Person A:** "Good afternoon everyone. Today we present *Learning When to Trust*: calibrated failure prediction for vanishing-point camera orientation and horizon estimation from a single image, framed around real-time Augmented Reality."
- **Person B:** "I'll cover the learning, calibration, and hybrid gating side in the second half; first, [Person A] will introduce the AR problem, the classical failure gap, and our vanishing-point upgrades."

---

### Slide 2 — Motivation: Why AR Needs Reliable "Up" `[0:30 – 1:15 | Person A]`
- "Every Augmented Reality app—whether placing virtual furniture on a living-room floor, leveling signage, or re-localizing after IMU drift—must answer one geometric question from the camera image: **which way is up?**"
- "Even a 5 to 10 degree tilt error makes virtual objects float or slice through the floor."
- "Today, engineers face a painful trade-off. Classical vanishing-point pipelines built on Canny edges, Hough lines, and RANSAC run in just **18.3 milliseconds on a CPU**—about 50 frames per second—and reach sub-degree precision on buildings. On the other hand, modern deep calibration networks like ETH Zurich's **GeoCalib (ECCV 2024)** handle trees and sky robustly, but take **1758 ms on CPU** (nearly **96× slower**) and **382 ms even on an Apple M2 GPU**."
- "Our core idea is simple: don't blindly trust classical geometry, and don't pay deep-learning compute on every frame. **Learn a calibrated model that predicts when the classical estimate is about to fail**, and only fall back to GeoCalib—or abstain—on those risky frames."

---

### Slide 3 — The Research Gap: Silent Catastrophic Failure `[1:15 – 2:10 | Person A]`
- "Why doesn't the classical pipeline already warn us? Because RANSAC always returns *some* hypothesis, even when the scene is pure foliage or sky—it fails **silently**."
- "On the left of Figure 1, we plot normalized horizon error against the number of detected Hough segments across 4,000 real images. Notice two crucial insights: first, when fewer than 30 lines are detected, error spikes sharply. Second—and this is critical—look at the upper right: scenes with **150 to 300 detected lines still fail catastrophically** because foliage, crowds, and chaotic clutter produce hundreds of short, incoherent edges. That's why a simple line-count threshold only gets **0.602 AUROC**."
- "On the right, look at the heavy failure tail on LaMAR2k AR phone captures: our classical median gravity error is an impressive **1.15°**, yet the mean explodes nearly **7× higher to 7.81°** because **27.8%** of frames fail silently."

---

### Slide 4 — Datasets & Evaluation Protocol `[2:10 – 2:55 | Person A]`
- "We verified dataset availability upfront and assigned each of our **4,102 real-world images** a distinct scientific job—zero synthetic shortcuts."
- "**YorkUrbanDB** (102 calibrated indoor/outdoor urban images) is strictly used to evaluate vanishing-point angular accuracy (`AA@3°/5°/10°`) and ablate our RANSAC upgrades, because 102 images is far too small to train a failure predictor."
- "Note that *Horizon Lines in the Wild* requires manual lab approval with no direct public download—though we ship a drop-in HLW CSV adapter—so we train and evaluate our predictor on two larger, immediately reproducible ETH Zurich benchmarks: **LaMAR2k** (2,000 real smartphone/HoloLens AR captures) and **MegaDepth2k** (2,000 in-the-wild outdoor Flickr SfM scenes, matching HLW's exact domain)."
- "We enforce a strict **50% Train / 25% Calibration / 25% Test** split with zero leakage: model selection uses 5-fold training CV only, while post-hoc calibration and conformal bounds fit strictly on the held-out calibration split."

---

### Slide 5 — Person A Method: Three Principled RANSAC Upgrades `[2:55 – 4:05 | Person A]`
- "Before predicting failures, we first make the classical estimator as strong and principled as possible, testing four progressive variants:"
- "**V0 Baseline** is standard adaptive Canny + Probabilistic Hough + uniform unweighted 2-line RANSAC with binary inlier counts and sequential deflation."
- "**V1 (+Length-Weighted MSAC)** fixes short-edge noise: short foliage segments have angular variance proportional to $1/L_i$. We switch to length-proportional importance sampling and truncated quadratic MSAC scoring weighted by pixel length $L_i$, using exact projective midpoint-to-VP angle residuals that remain exact even for vanishing points at infinity."
- "**V2 (+Manhattan $SO(3)$ 3-Line RANSAC)** replaces sequential deflation with a minimal 3-line orthogonal frame solver: two lines give $\mathbf{v}_1$, a third gives $\mathbf{v}_2 = \mathbf{v}_1 \times \mathbf{n}_c$, and $\mathbf{v}_3 = \mathbf{v}_1 \times \mathbf{v}_2$, jointly scored over $SO(3)$."
- "**V3 (+Lie-Algebra $\mathfrak{so}(3)$ Huber-IRLS)** eliminates minimal-sample quantization error via damped Gauss–Newton updates on $\mathfrak{so}(3)$. And here is our bridge to Person B: the $3\times 3$ Gauss–Newton Hessian $H = J^\top W J$ is the exact **Fisher Information Matrix** of the 3-DoF rotation—when geometry is under-constrained, its smallest eigenvalue collapses to zero, giving us a free mathematical observability cue!"

---

### Slide 6 — Person A Results: VP Accuracy & Ablations `[4:05 – 5:15 | Person A]`
- "Figure 2 and the YorkUrbanDB table prove that every single upgrade pulls its weight."
- "On YorkUrbanDB, median vanishing-point error drops **68%**, from **2.36°** in V0, to **1.56°** with length-MSAC, to **0.99°** with $SO(3)$ orthogonality, down to **0.90°** with IRLS—while `AA@3°` more than doubles from **30.9%** to **60.2%**."
- "And look closely at the bottom two rows: on structured urban imagery, our **18.3 ms classical V3 achieves 0.75° median gravity error**, actually **outperforming GeoCalib's 0.88° median** at ~96× lower CPU compute! GeoCalib only beats us in Horizon AUC (**90.4% vs 84.5%**) because of classical's unwarned failure tail. Now [Person B] will show how we predict and eliminate that failure tail."

---

### Slide 7 — System Architecture: Learning When to Trust `[5:15 – 6:05 | Person B]`
- "Thanks [Person A]. Here is our end-to-end gated AR architecture."
- "Every frame passes through our fast Classical V3 estimator (~18.3 ms CPU). From its intermediate lines, residuals, Fisher Hessian, and 5 fast jackknife restarts, we extract **45 zero-neural-network diagnostic features** in under 1 millisecond, and score them with a calibrated failure predictor in under 0.2 milliseconds."
- "If predicted failure probability $\hat{p}_{\text{fail}} \le \theta$, we immediately trust Classical V3 and skip the neural network entirely. If $\hat{p}_{\text{fail}} > \theta$, we operate in either **Mode A (Selective Abstention)**—flagging low confidence in the AR HUD—or **Mode B (Hybrid Fallback)**—invoking GeoCalib only on that minority of risky frames."
- "Crucially, calibrating $\hat{p}_{\text{fail}}$ on a held-out split lets us attach **finite-sample Conformal Selective Risk guarantees**."

---

### Slide 8 — 45 Diagnostic Features & Progressive Ablation `[6:05 – 7:00 | Person B]`
- "Our 45 features span five physically grounded families: (1) Line statistics including 18-bin orientation entropy—sharp on buildings, flat on trees; (2) RANSAC consensus balance and the score margin between the #1 hypothesis and the best distinct alternative; (3) **5-restart jackknife bootstrap zenith spread and $\mathfrak{so}(3)$ Fisher Hessian eigenvalues**; (4) Structure-tensor gradient coherence and upper/lower edge ratios that detect sky; and (5) geometric roll/pitch plausibility priors."
- "Look at the progressive feature-group ablation on the right: line statistics alone stall around **0.70–0.73 AUROC**. Adding RANSAC consensus gives a massive **+0.18 to +0.20 jump**, and every subsequent group—stability/Fisher, scene structure, and geometric priors—monotonically improves both AUROC and selective AURC."

---

### Slide 9 — Failure Detection ROC & Calibration `[7:00 – 7:55 | Person B]`
- "Figure 3 shows held-out test performance across models and calibration methods."
- "On the left, naive heuristics lag far behind: line count gets **0.602 AUROC**, inlier count gets ~0.75, and even our standalone bootstrap-spread feature reaches ~0.81. Combining all 45 cues in our calibrated ensemble reaches **0.928 AUROC on LaMAR2k** and **0.905 AUROC on MegaDepth2k**, slashing selective AURC nearly **3.7×** compared to line count."
- "On the right, reliability diagrams verify that post-hoc Platt scaling aligns predicted probabilities tightly to observed failure rates—achieving **ECE of 0.039** on LaMAR2k and cutting overconfident PyTorch MLP calibration error in half."

---

### Slide 10 — Centerpiece Headline Result: Risk–Coverage & Pareto `[7:55 – 9:10 | Person B]`
- "This is our single most important slide—our measurable claim verified in one picture across both LaMAR2k AR captures (top) and MegaDepth2k wild scenes (bottom)."
- "On the left, the **Risk–Coverage curve** plots selective horizon error as we tighten coverage from 100% down toward 10%. Our calibrated gate (red) dramatically outperforms line-count and inlier heuristics and hugs the theoretical **Oracle lower bound** (dashed black)."
- "On the right, the **Accuracy vs. Compute Pareto frontier** translates gating into real AR latency. Look directly at the star marker at **80% classical coverage** on LaMAR2k—meaning GeoCalib runs on only **1 in 5 frames**: our gated system reduces mean horizon error by **55.8%** compared to classical-only, **recovering 80% of GeoCalib's entire accuracy gain**, at just **21.1% of GeoCalib's CPU compute** (**4.7× faster**, and **4.0× faster** on Apple M2 GPU)!"

---

### Slide 11 — Cross-Dataset Generalization & Conformal Safety `[9:10 – 10:05 | Person B]`
- "A fair examiner question is: *does this predictor overfit to one dataset's cameras?* Figure 5 proves it does not."
- "Panel (a) shows top permutation importances—dominated by universal projective quantities like orientation entropy, Fisher Hessian eigenvalues, and RANSAC score margin."
- "Panel (b) and the table show **strict zero-shot cross-dataset transfer**: a gate trained only on outdoor Flickr SfM photos (MegaDepth2k) achieves **0.895 AUROC zero-shot** on real AR phone frames (LaMAR2k), and conversely LaMAR→MegaDepth achieves **0.867 AUROC**. Even better, while base-rate differences shift zero-shot ECE, just **100 target labels** of lightweight Platt recalibration—freezing all model weights—immediately restore ECE down to **0.027**!"
- "Finally, Panel (c) shows **Learn-Then-Test Conformal Selective Risk Control**: for every target failure budget $\alpha \in \{5\%, 10\%, 15\%, 20\%\}$, our held-out empirical failure rate sits strictly below $\alpha$—**100% of finite-sample safety guarantees satisfied** (e.g., at $\alpha=15\%$, test risk is only 9.2% while keeping 74% AR coverage)."

---

### Slide 12 — Honest Comparison with GeoCalib `[10:05 – 10:55 | Person B]`
- "We want to be completely honest about where GeoCalib wins versus where our hybrid wins."
- "GeoCalib clearly wins on pure organic scenes without man-made edges, and when camera focal length $K$ is completely unknown (because GeoCalib jointly estimates vertical FoV, whereas classical V3 with a fixed $f=\max(W,H)$ prior loses accuracy on extreme zoom lenses)."
- "Where our hybrid wins is real-world **mobile and edge AR**: OS camera APIs like ARKit and ARCore already give us exact intrinsics $K$, and running GeoCalib at 30–60 FPS on mobile hardware is prohibitive. At 70–80% coverage, our gated system achieves **3.06° mean gravity error** at **3–5× lower compute**, while preserving Classical V3's sub-degree precision on architectural scenes."

---

### Slide 13 — Qualitative AR Showcase `[10:55 – 11:45 | Both]`
- **Person A:** "Figure 6 makes the AR impact concrete by projecting a gravity-aligned 3D floor grid and virtual cube onto real held-out frames. In Row 1, a structured scene receives low failure probability—our gate trusts Classical V3, skips GeoCalib, and anchors the virtual cube dead-level in ~20 ms."
- **Person B:** "In Rows 2 and 3, cluttered and line-scarce scenes cause Classical V3 to fail silently, tilting the AR cube wildly off the true floor. Our calibrated gate immediately spikes $\hat{p}_{\text{fail}}$, rejects the classical output, and routes the frame to GeoCalib—snapping the virtual floor and cube flush with the ground-truth dashed green horizon."

---

### Slide 14 — Limitations & Conclusions `[11:45 – 12:25 | Both]`
- **Person A:** "To conclude honestly, three limitations guide future work: zenith sign disambiguation currently assumes roughly upright roll ($\pm 45^\circ$), unknown intrinsics degrade classical accuracy without EXIF/API $K$, and extending per-frame gating into a temporal AR IMU/Kalman filter could cut fallback rates even below 5%."
- **Person B:** "In summary, we delivered three verified contributions: (1) principled RANSAC/$SO(3)$/IRLS upgrades cutting YorkUrban VP error 68% to 0.90°; (2) a calibrated 45-feature failure predictor reaching 0.928 AUROC with zero-shot transfer and 100% satisfied conformal guarantees; and (3) a hybrid AR system recovering 80% of GeoCalib's gain at 21.1% CPU compute. Thank you—we're happy to take questions!"

---

## Anticipated Examiner Q&A Cheat-Sheet (8 High-Yield Questions)

1. **Q: Why did you use MegaDepth2k + LaMAR2k instead of Horizon Lines in the Wild (HLW)?**
   - *A:* Checking download availability upfront revealed HLW requires manual lab form approval from WashU with no public direct link. MegaDepth2k (2,000 outdoor Flickr SfM photos) matches HLW's exact SfM-derived in-the-wild distribution, while LaMAR2k (2,000 real AR phone captures) aligns directly with our AR framing—and we still provide a drop-in HLW CSV loader (`src/datasets/hlw.py`) so the exact same pipeline runs on HLW out of the box.

2. **Q: Doesn't giving Classical V3 ground-truth intrinsics $K$ give it an unfair advantage over GeoCalib?**
   - *A:* Great question—we explicitly evaluate **both** regimes! In mobile AR (ARKit/ARCore), exact factory-calibrated intrinsics $K$ are provided by the OS camera API on every frame, so Known-$K$ reflects real AR deployment (and we also give GeoCalib Known-$K$ for horizon projection so the comparison is fair). For pure uncalibrated single images without EXIF, we also evaluated uncalibrated Prior-$K$ ($f = \max(W,H)$) in Table 1 and verified our failure gate still achieves **~0.89 AUROC** even without $K$.

3. **Q: Why not just use GeoCalib's own internal `gravity_uncertainty` instead of running classical first?**
   - *A:* GeoCalib only outputs `gravity_uncertainty` *after* paying 100% of the deep neural network + Levenberg–Marquardt compute cost (1758 ms CPU / 382 ms GPU). Our failure predictor runs on classical outputs in **<1.2 ms** *before* deciding whether GeoCalib is needed at all, saving ~75–80% of deep compute!

4. **Q: Why is the Classical V3 failure rate 26% on LaMAR2k but 67% on MegaDepth2k?**
   - *A:* Two physical reasons: (1) MegaDepth2k includes many outdoor landmarks surrounded by trees, sky, statues, and crowds with weak Manhattan structure; (2) MegaDepth2k includes narrow-FoV telephoto zoom lenses (`vFoV ~ 20°–35°`), where even a modest $4.5^\circ$ pitch error shifts the horizon by $f\tan(4.5^\circ)/H \approx 16\%$ of image height! Notice our gate adapts seamlessly to both regimes (0.928 and 0.905 AUROC).

5. **Q: How does your bootstrap stability feature work, and what is its latency overhead?**
   - *A:* We run 4 lightweight jackknife restarts on random 80% subsets of detected Hough segments (using 1/4 the RANSAC iterations and 4 IRLS steps) and measure the mean/max/std pairwise angular spread of the resulting zenith vectors. On clean architecture, all subsamples lock onto the exact same frame (<0.5° spread); on foliage/clutter they scatter >15°. Total classical latency increases modestly from 11.3 ms to 18.3 ms—still ~96× faster than GeoCalib CPU.

6. **Q: Why did zero-shot ECE rise under cross-dataset transfer, and how did you fix it?**
   - *A:* Ranking quality (`AUROC`) transfers strongly zero-shot (0.895 MegaDepth→LaMAR) because geometric cues are universal, but **base failure rates** differ sharply between domains (67% on MegaDepth vs. 26% on LaMAR). Platt scaling has only 2 scalar parameters (slope + intercept), so refitting *only* those 2 parameters on 100 target calibration images—keeping the entire predictor frozen—immediately corrects base-rate shift and restores ECE to **0.027**.

7. **Q: What exactly does your Conformal Selective Risk Control (Learn-Then-Test) guarantee?**
   - *A:* Unlike ad-hoc probability thresholds, LTT makes zero parametric distributional assumptions (only exchangeability of calibration and test frames). Using Bonferroni-corrected exact Clopper–Pearson binomial upper bounds on the calibration set, it selects $\theta^*$ such that with probability $\ge 1 - \delta$ (95%), the selective failure rate on unseen accepted AR frames will not exceed user tolerance $\alpha$. Every single test budget ($5\%, 10\%, 15\%, 20\%$) satisfied its guarantee empirically.

8. **Q: Could you replace Canny + Hough with LSD or a neural line detector like HAWP/LETR?**
   - *A:* Yes, our modular `LineDetectionResult` interface makes swapping detectors trivial. We deliberately built on Canny + Probabilistic Hough to stay strictly classical, ultra-fast (<5 ms edge/line stage), and faithful to the project scope; neural line detectors (LETR/HAWP) would erode the compute advantage over GeoCalib!
