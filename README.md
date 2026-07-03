# ExplainCrash

**An interactive, multi-method explainable-AI system for dashcam crash detection.**

ExplainCrash couples a two-stream deep crash detector with ten complementary explanation
tools and a real-time web interface. It doesn't just predict whether a clip contains a
crash — it shows *where* the model looked, *when* risk emerged, *which* scene attributes
mattered, and *what would change the decision*.

> 📄 A research paper describing the system, its explanation suite, and a quantitative
> faithfulness study is included in this project's `paper/` companion (or see the arXiv
> preprint once published).

---

## Architecture

```
              ┌── visual stream ──────────────────────────────────────┐
 dashcam clip │  16 sampled frames → ResNet-50 → 2-layer transformer  │
 (N frames)   │  → learned attention pooling → 512-d clip embedding   ├─→ concat → fusion
              ├── object stream ──────────────────────────────────────┤    (640→256→1)
              │  YOLOv8n on ALL N frames → 20 aggregate scene         │    → σ → crash
              │  features (density, box-area/looming, confidence,     │      probability
              │  trend) → z-score → MLP → 128-d embedding             │
              └───────────────────────────────────────────────────────┘
```

~31M parameters. Trained on the road subset of the **Taiwan Vehicle Collision Dataset**
(2nd AVA Challenge @ IEEE MIPR 2024, ACVLab NCKU). Validation: AUC 0.726, F1 0.615 at
the recall-oriented operating threshold τ = 0.10 (stored in the checkpoint).

## The explanation suite

| Question | Tool | Method family |
|---|---|---|
| Where? | Grad-CAM on the last conv block | gradient |
| Where? | Occlusion sensitivity maps (batched, ~16× speed-up) | perturbation |
| When? | Temporal attention weights | intrinsic |
| When? | Progressive risk timeline (prefix replay) | perturbation |
| Which? | Gradient×input attribution on 20 named features | gradient |
| What if? | Critical-frame removal counterfactuals (+ random baseline) | perturbation |
| What if? | Per-frame leave-one-out contributions | perturbation |
| What if? | Live feature what-if sliders | perturbation |
| What if? | Decision-threshold sensitivity sweep | post-hoc |
| Summary | Templated natural-language report (no LLM) | post-hoc |

All explanations are computed against the deployed model itself — no surrogate.

## Quickstart

```bash
python -m venv venv
venv/Scripts/activate        # Windows  (source venv/bin/activate on Linux/macOS)
pip install -r requirements.txt
```

**1. Get the model weights** (not in the repo — 373 MB):
download `best_fusion_model.pt` from the
[Kaggle model page](https://www.kaggle.com/models/mightyflavor/fusion-model)
and place it in the project root.
`yolov8n.pt` is downloaded automatically by ultralytics on first run.

**2. Get sample clips** (optional, for the sample browser):
the data belongs to the [2nd AVA Challenge](https://www.kaggle.com/competitions/2nd-ava-challenge-ieee-mipr-2024)
(Taiwan Vehicle Collision Dataset, ACVLab NCKU) and cannot be redistributed here.
Accept the challenge terms, download the road subset, and place clip folders under
`FYP Sample/` (e.g. `FYP Sample/road_0004/00001.jpg …`). Without samples you can still
analyse your own uploads (images or video) through the UI.

**3. Run:**

```bash
python app.py
# open http://localhost:5000
```

CPU is sufficient; CUDA is used automatically when available. First-contact analysis of
a clip is dominated by YOLO feature extraction over all frames (cached afterwards).

## Using the app

- **Predict** — pick a sample or upload frames/video; *Quick Analyze* for the score,
  *Full Analysis* for the complete explanation suite.
- **Overview tab** — frame viewer with raw / YOLO-box / Grad-CAM / combined overlays and playback.
- **Explain tab** — probability gauge, attention chart, risk-evolution timeline, Grad-CAM
  filmstrip, occlusion explorer (gradient vs perturbation side-by-side), threshold
  sensitivity, natural-language report.
- **Detection tab** — feature attributions, the full feature table, per-frame vehicle counts.
- **What If? tab** — frame-removal counterfactuals with a random baseline, leave-one-out
  contributions, and live feature sliders that re-run the model.
- **History / Compare / Analytics** — persisted per-session prediction management.

### Reading the counterfactual tools honestly

Frame "removal" preserves tensor shape by nearest-neighbour duplication, which
*substitutes* rather than deletes evidence — the probability can move in either
direction. The feature what-if sliders amplify the object stream's fusion-level effect
(~8×) so the direction of change is visible; treat their output as a directional
sensitivity indicator. Both caveats are shown in the corresponding UI cards.

## Project structure

```
app.py                 Flask service: pipeline, caching, 30+ API endpoints
model.py               Fusion model + Grad-CAM / occlusion / attribution / timeline
static/js/app.js       Single-page client (dependency-free, hand-built SVG charts)
static/css/style.css   Dark/light design system
templates/index.html   App shell
grad-cam.ipynb         Original Grad-CAM exploration notebook (Kaggle paths)
requirements.txt       Python dependencies
```

## Dataset & acknowledgements

Dashcam data: **Taiwan Vehicle Collision Dataset (TVCD)**, collected and annotated by
[ACVLab, National Cheng Kung University](https://sites.google.com/view/tvcd-tw), released
through the AVA challenge series ([ICME 2023](https://www.kaggle.com/competitions/ava-challenge),
[MIPR 2024](https://www.kaggle.com/competitions/2nd-ava-challenge-ieee-mipr-2024)).
Obtain the data from the original challenge under its terms; do not redistribute.

This system is an audit and analysis instrument for engineers and analysts — not an
autonomous adjudicator of fault.
