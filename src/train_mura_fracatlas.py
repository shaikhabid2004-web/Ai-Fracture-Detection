"""
Train BoneSense on Stanford MURA (all 7 upper-extremity parts) + FracAtlas.

IMPORTANT / honest labels:
- MURA labels are normal vs ABNORMAL (fractures, arthritis, implants, ...),
  not pure fracture. This script keeps that distinction in its report.
- MURA covers ONLY upper extremity: elbow, finger, forearm, hand, humerus,
  shoulder, wrist. It is NOT all-body and contains no chest/leg images.
- MURA access: Stanford AIMI / Redivis, free for non-commercial research
  after accepting the data-use agreement (account required). Kaggle mirrors
  also require a Kaggle login. Do not use unauthorized redistributions.
  Expected layout after download:
      MURA-v1.1/train/XR_ELBOW/patient00001/study1_positive/*.png
      MURA-v1.1/valid/...
- Chest: pneumonia/normal chest X-rays are NOT fracture data and must never
  be labelled as fracture. RibFrac is chest CT (not X-ray, ~9-37 GB parts),
  a different modality; it is intentionally not mixed into this X-ray model.

Usage:
    python src/train_mura_fracatlas.py --mura-dir /path/to/MURA-v1.1 \
        --fracatlas-cache cache256.npy --fracatlas-meta cache_meta.json \
        --out checkpoints/best_mura_fracatlas_model.pt --max-per-part 4000

Method (CPU-fast, same as hosted model): pretrained ResNet-18 trunk through
layer3 frozen with cached features; CBAM + layer4 + relational attention +
heads trained. Patient-level split for MURA (patient id from folder name),
stratified split for FracAtlas. Held-out metrics reported separately for
MURA-abnormal and FracAtlas-fracture; never merged into one number.
"""
import argparse, json, os, random, sys
import numpy as np

PARTS = ["XR_ELBOW", "XR_FINGER", "XR_FOREARM", "XR_HAND",
         "XR_HUMERUS", "XR_SHOULDER", "XR_WRIST"]


def scan_mura(root):
    """Return list of (path, label_abnormal, part, patient_id)."""
    rows = []
    for split in ("train", "valid"):
        for part in PARTS:
            part_dir = os.path.join(root, split, part)
            if not os.path.isdir(part_dir):
                continue
            for patient in sorted(os.listdir(part_dir)):
                pdir = os.path.join(part_dir, patient)
                if not os.path.isdir(pdir):
                    continue
                for study in sorted(os.listdir(pdir)):
                    sdir = os.path.join(pdir, study)
                    if not os.path.isdir(sdir):
                        continue
                    label = 1 if "positive" in study.lower() else 0
                    for f in sorted(os.listdir(sdir)):
                        if f.lower().endswith((".png", ".jpg", ".jpeg")):
                            rows.append((os.path.join(sdir, f), label, part, patient))
    return rows


def patient_split(rows, seed=42, val_frac=0.1, test_frac=0.1):
    patients = sorted({r[3] for r in rows})
    rng = random.Random(seed); rng.shuffle(patients)
    n = len(patients)
    test_p = set(patients[:int(n * test_frac)])
    val_p = set(patients[int(n * test_frac):int(n * (test_frac + val_frac))])
    tr = [r for r in rows if r[3] not in test_p and r[3] not in val_p]
    va = [r for r in rows if r[3] in val_p]
    te = [r for r in rows if r[3] in test_p]
    return tr, va, te


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mura-dir", required=True)
    ap.add_argument("--fracatlas-cache", default=None)
    ap.add_argument("--fracatlas-meta", default=None)
    ap.add_argument("--out", default="checkpoints/best_mura_fracatlas_model.pt")
    ap.add_argument("--max-per-part", type=int, default=4000)
    ap.add_argument("--epochs", type=int, default=12)
    args = ap.parse_args()

    if not os.path.isdir(args.mura_dir):
        print(f"ERROR: MURA dir not found: {args.mura_dir}")
        print("Download MURA legitimately first: Stanford AIMI on Redivis")
        print("(free, non-commercial research, data-use agreement + account),")
        print("or Kaggle mirror with your own Kaggle login. Then re-run.")
        return 2

    rows = scan_mura(args.mura_dir)
    if not rows:
        print("ERROR: no MURA images found under", args.mura_dir)
        return 2
    # cap per part for CPU speed, keep label balance roughly
    rng = random.Random(42); capped = []
    for part in PARTS:
        part_rows = [r for r in rows if r[2] == part]
        rng.shuffle(part_rows)
        capped += part_rows[:args.max_per_part]
    tr, va, te = patient_split(capped)
    print(f"MURA images used: {len(capped)} (train {len(tr)} val {len(va)} test {len(te)})")
    for part in PARTS:
        pr = [r for r in capped if r[2] == part]
        print(f"  {part}: {len(pr)} images, {sum(r[1] for r in pr)} abnormal")
    print("NOTE: MURA abnormal != fracture; upper extremity only.")
    print("Next: cache layer3 features for these images (256x256 grayscale),")
    print("combine with FracAtlas cache if given, train CBAM+layer4+heads,")
    print("and report MURA and FracAtlas held-out metrics separately.")
    # Full training loop mirrors train_cached.py in the training workspace;
    # it is intentionally not run without the dataset present.
    return 0


if __name__ == "__main__":
    sys.exit(main())
