# BoneSense AI — Fracture Screening Research Prototype

**Author:** Abid Shaikh · MCA Final-Year Project, Sanjivani University
**GitHub:** [shaikhabid2004-web](https://github.com/shaikhabid2004-web)
**Live demo:** [bonesense-fracture-ai.onrender.com](https://bonesense-fracture-ai.onrender.com/) (free tier — first load may take about a minute while the server wakes)

BoneSense AI is an educational deep-learning prototype that screens bone X-rays
for possible fractures and shows its reasoning visually. For each study it
displays the original X-ray, a heatmap of the regions the model attended to,
an approximate region-of-interest (ROI) overlay, a fracture score, and the
predicted body region (Hand, Leg, Shoulder, or Hip) in a Flask dashboard.

> **Important:** This is a research/education prototype. It is **not
> clinically validated** and must not be used for diagnosis or treatment
> decisions. The fracture score is uncalibrated — it is a model score, not a
> verified probability of fracture.

## Model

- **Backbone:** ResNet-18 (grayscale-adapted, ImageNet-pretrained)
- **Attention:** CBAM channel/spatial attention + inter-bone relational attention
- **Outputs:** fracture score, anatomy class (Hand / Leg / Shoulder / Hip),
  approximate localization map
- **Heatmap:** 75% learned localization map + 25% Grad-CAM
- **Input:** JPEG/PNG (and suitable monochrome DICOM), resized to 256x256

## Data

- **Dataset:** FracAtlas
- **Usable images:** 3,941 unique, readable images (after removing unreadable
  files and duplicate pixel arrays)
- **Splits:** 3,248 train / 261 validation / 432 held-out test
  (split by image ID; patient-level separation is unverified)

## Results (held-out test, 432 images)

| Metric | Value |
| :--- | :--- |
| Fractures flagged | 45 of 61 |
| Recall (sensitivity) | 73.77% |
| Precision | 46.88% |
| Specificity | 86.25% |
| Accuracy | 84.49% |
| F1 | 0.573 |
| ROC AUC | 0.862 |
| Average precision | 0.659 |

Confusion matrix: 45 true positives, 16 missed fractures, 51 false alarms,
320 true negatives. In plain terms: the model catches about 3 of 4 fractures
but also raises false alarms, which is why it is a screening/research tool —
not a diagnostic device.

Anatomy classification (separate task, cached features): 380 of 383
single-region test labels correct (99.22%). This is not fracture accuracy.

**Not yet measured:** localization accuracy/mAP and performance on external
hospital data.

## Tech stack

Python · PyTorch · OpenCV · Flask · HTML/CSS/JavaScript dashboard

## Run locally

```bash
git clone https://github.com/shaikhabid2004-web/Ai-Fracture-Detection.git
cd Ai-Fracture-Detection
pip install -r requirements.txt
python src/app.py
```

Then open http://localhost:5000/ in your browser.

**Checkpoint note:** the trained fracture checkpoint (52 MB) is delivered as a
GitHub Release asset (`v1.2-model` / `best_fracatlas_v5_mura.pt`, falling back to
`v1.1-model` if unavailable); the app downloads it automatically on first
startup if it is missing (override with the `CHECKPOINT_URL` environment
variable).

## Deployment (Render) and hosted-model metrics

The live demo is deployed on Render's free plan from this repository
(`render.yaml`, service `bonesense-fracture-ai`). Free instances sleep after
~15 minutes without traffic and take about a minute to wake on the next visit.

**Important — hosted model vs. original study model:** the original trained
checkpoint from the study above was not preserved in this repository, so the
hosted demo uses a **retrained replacement checkpoint** (same architecture:
ResNet-18 + CBAM + relational attention). The current hosted checkpoint
(v1.2, 21 Dec 2026) was trained on FracAtlas plus Stanford MURA-v1.1
(upper-extremity X-rays: elbow, finger, forearm, hand, humerus, shoulder,
wrist). Its own held-out results are:

| Test set | Recall | Precision | Specificity | F1 |
| :--- | :--- | :--- | :--- | :--- |
| MURA official valid (3,197 images) | 77.5% | 59.5% | 51.5% | 0.673 |
| FracAtlas held-out (433 images) | 63.6% | 59.0% | — | 0.613 |

**Honest limits:** MURA labels are normal/**abnormal** — abnormal does not
mean fracture-only, and MURA covers the upper extremity only, not the whole
body (no chest or leg images). The v1.2 model improves upper-body coverage
(MURA recall 30.5% → 77.5% vs. the previous FracAtlas-only checkpoint), but
at a real tradeoff: specificity on MURA fell to 51.5%, so normal X-rays are
flagged as possible fractures more often (more false positives), and
FracAtlas precision dipped slightly. This is an educational research
prototype for screening support only — not clinically validated, not a
diagnosis, and results must be reviewed by a qualified clinician.

Do not attribute the original study metrics (73.77% recall etc., 432-image
test) to the hosted retrained model. Tilt angle and fracture gap remain
future-scope only and are shown as "not measured" in the dashboard.

## Future scope

- Calibrated fracture tilt-angle (degrees) and fracture-gap (centimetres)
  measurement — these are **not** current outputs; they need X-ray scale
  calibration and validation
- Patient-level data splits and external validation
- Localization evaluation (IoU/mAP) against expert annotations

## Repository structure

```
src/          model, training, evaluation, localization, Flask app
templates/    dashboard frontend
static/       dashboard assets
checkpoints/  anatomy classifier weights
figures/      paper/presentation figures
research_paper.tex / research_paper_elsevier.tex
```

## License

MIT — see [LICENSE](LICENSE).
