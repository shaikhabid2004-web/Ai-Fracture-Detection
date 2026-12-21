# BoneSense AI — Datasets

BoneSense AI is an educational fracture-screening **research prototype**, not a
clinically validated diagnostic tool. It is trained on two public datasets,
described honestly below. **No dataset images are redistributed in this
repository** (except the small demo samples in `sample_data/`); download each
dataset from its official source using the links and licence notes here.

## 1. FracAtlas

- **What it is:** Musculoskeletal radiographs with fracture / no-fracture
  labels (plus bounding boxes and segmentation masks for a subset), collected
  from three hospitals in Bangladesh.
- **Body parts:** Hand, shoulder, leg, and hip.
- **Size:** 4,083 images in the paper (717 fracture-positive, 3,366
  fracture-negative). In this project, 3,941 unique readable images remained
  after removing unreadable files and duplicate pixel arrays.
- **Labels:** Image-level fracture vs no fracture — a true fracture label.
- **Download:** Figshare, DOI
  [10.6084/m9.figshare.22363012](https://doi.org/10.6084/m9.figshare.22363012)
  (no account needed). Paper: Abedeen et al., *Scientific Data* 2023,
  DOI [10.1038/s41597-023-02432-4](https://doi.org/10.1038/s41597-023-02432-4).
- **Licence:** Creative Commons Attribution 4.0 International
  ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) — reuse and
  redistribution are allowed **with attribution** to the authors above.
  The few demo X-rays in `sample_data/` are FracAtlas images shared under
  this licence with that attribution.
- **Splits used here:** Train / validation / held-out test split by image
  (patient-level separation is unverified because the dataset has no patient
  identifiers). The hosted-model training used 3,233 train / 275 validation /
  433 held-out test.

## 2. MURA (Stanford)

- **What it is:** Upper-extremity radiographs from Stanford Hospital, labelled
  by radiologists as **normal vs abnormal**.
- **Body parts (7, upper extremity only):** Elbow, finger, forearm, hand,
  humerus, shoulder, and wrist. MURA contains **no chest, leg, hip, or spine
  images** — it is not an all-body dataset.
- **Size:** MURA-v1.1 has 40,009 images (36,812 train / 3,197 official
  validation in the release; the copy used here contained 36,808 train /
  3,197 validation images).
- **Labels — important:** "Abnormal" means any abnormality (fracture,
  arthritis, implants, degenerative changes, etc.). **Abnormal is not the
  same as fracture.** Metrics reported on MURA in this project measure
  abnormality detection, not fracture detection, and are always reported
  separately from FracAtlas fracture metrics.
- **Download:** Official source is Stanford AIMI on Redivis —
  <https://stanford.redivis.com/AIMI/datasets> (search "MURA: MSK Xrays").
  Access is free for non-commercial research after creating an account and
  accepting the data-use agreement. Kaggle mirrors (for example
  `cjinny/mura-v11`, `kmader/mura-bone-xrays`) require a Kaggle login.
- **Licence / redistribution:** MURA is provided under Stanford's data-use
  terms for research. **Do not redistribute MURA images** — that is why no
  MURA images are included in this repository. Download your own copy from
  an official source above and accept the terms yourself.
- **Splits used here:** The official validation set (3,197 images) is held
  out as the test set. A patient-disjoint validation set is carved from the
  official train split (patients in validation never appear in training),
  and the remaining official-train images are used for training.
- **Citation:** Rajpurkar et al., "MURA Dataset: Towards Radiologist-Level
  Abnormality Detection in Musculoskeletal Radiographs", arXiv:1712.06957.

## What is NOT used, and why

- **Chest X-rays:** Common Kaggle chest datasets are pneumonia vs normal —
  that is not fracture data and is never labelled as fracture here. RibFrac
  is chest **CT**, a different modality from X-ray, and is not mixed into
  this X-ray model.
- **Tilt angle / fracture gap:** Not measured by the current model. Those
  remain future-scope ideas that would need calibrated scale references and
  separate validation.

## Training

The hosted model is a grayscale ResNet-18 with CBAM attention and inter-bone
relational attention, input 256x256. Training is CPU-fast: the backbone
through layer3 is frozen with cached features, and layer4's second block,
the relational attention, and the heads are trained.

1. Download FracAtlas from Figshare and MURA from an official source above.
2. Arrange MURA as `MURA-v1.1/train/XR_ELBOW/patient00001/study1_positive/*.png`
   (and similarly for `valid/` and the other six parts).
3. See `src/train_mura_fracatlas.py` for the training entry point and its
   honest-label notes:

   ```bash
   python src/train_mura_fracatlas.py --mura-dir /path/to/MURA-v1.1 \
       --fracatlas-cache cache256.npy --fracatlas-meta cache_meta.json \
       --out checkpoints/best_mura_fracatlas_model.pt
   ```

4. Report FracAtlas fracture metrics and MURA abnormality metrics
   **separately** — never merge them into one number, and never tune the
   decision threshold on the test sets.

## Model versions and data

- **v2** (`v1.1-model` release): FracAtlas only.
- **v5** (`v1.2-model` release, currently live): FracAtlas + a 7,000-image
  balanced MURA subset. MURA validation recall 77.5%, specificity 51.5%
  (more false positives on normal upper-extremity X-rays — the known
  tradeoff of favouring recall in a screening prototype).
- Later versions trained on the full MURA train pool are evaluated against
  v5 on the same held-out sets before any deployment decision.

## Attribution

- FracAtlas: Abedeen I, Rahman MA, Prottyasha FZ, Ahmed T, Chowdhury TM,
  Shatabda S. "FracAtlas: A Dataset for Fracture Classification,
  Localization and Segmentation of Musculoskeletal Radiographs."
  *Scientific Data* 2023;10:521. Dataset DOI 10.6084/m9.figshare.22363012,
  CC BY 4.0.
- MURA: Stanford AIMI / Stanford ML Group, Rajpurkar et al.,
  arXiv:1712.06957. Used under its data-use terms; not redistributed here.
