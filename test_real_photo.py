"""
test_real_photo.py — ARB Bracket Identification System
=======================================================
Standalone validation script for real bracket photos.

Expected folder layout:
    Real Images/
        3750590/  photo1.jpg  photo2.jpg ...
        4601064/  photo1.jpg  ...

Usage:
    python test_real_photo.py
"""

from pathlib import Path

_HERE = Path(__file__).parent

# ── CONFIG ────────────────────────────────────────────────────────────────────

YOLO_PATH       = _HERE / 'runs' / 'detect' / 'train_final' / 'weights' / 'best.pt'
REAL_IMAGES_DIR = _HERE / 'Real Images'
CONF_THRESHOLD  = 0.1
SAVE_OUTPUT     = True

# Engine paths (same as live_camera.py)
DB_PATH      = _HERE / 'brackets.json'
GNN_FP_PATH  = _HERE / 'models' / 'fingerprints.json'
CLIP_FP_PATH = _HERE / 'models' / 'clip_fingerprints.json'
RESNET_CKPT  = _HERE / 'models' / 'resnet_best.pt'

IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}

# ── DETECTION TEST ────────────────────────────────────────────────────────────

def run_detection_test(model):
    bracket_folders = sorted([d for d in REAL_IMAGES_DIR.iterdir() if d.is_dir()])
    if not bracket_folders:
        print(f"ERROR: No subfolders in {REAL_IMAGES_DIR}")
        print("  Expected: Real Images/<part_number>/photo1.jpg ...")
        return {}

    print(f"\n{'═'*60}")
    print(f"  YOLO Detection Test — {len(bracket_folders)} bracket folders")
    print(f"{'═'*60}\n")

    total_images   = 0
    total_detected = 0
    low_rate       = []
    first_images   = {}

    for folder in bracket_folders:
        pn     = folder.name
        images = sorted(f for f in folder.iterdir() if f.suffix.lower() in IMG_EXTS)
        if not images:
            print(f"  {pn}: no images found")
            continue

        first_images[pn] = images[0]

        results = model.predict(
            source=str(folder),
            save=SAVE_OUTPUT,
            conf=CONF_THRESHOLD,
            project=str(_HERE / 'runs' / 'detect'),
            name='test_real',
            exist_ok=True,
            verbose=False,
        )

        n_total    = len(results)
        n_detected = sum(1 for r in results if r.boxes and len(r.boxes) > 0)
        pct        = n_detected / n_total * 100 if n_total > 0 else 0.0

        total_images   += n_total
        total_detected += n_detected

        if pct < 50.0:
            low_rate.append((pn, pct))

        print(f"  {pn}: {n_detected}/{n_total} detected ({pct:.0f}%)")

    overall = total_detected / total_images * 100 if total_images > 0 else 0.0
    print(f"\n{'─'*60}")
    print(f"  Total images tested : {total_images}")
    print(f"  Total detected      : {total_detected}")
    print(f"  Overall rate        : {overall:.1f}%")

    if low_rate:
        print(f"\n  Brackets below 50% detection rate:")
        for pn, pct in low_rate:
            print(f"    {pn}: {pct:.0f}%")

    return first_images


# ── ENSEMBLE TEST ─────────────────────────────────────────────────────────────

def run_ensemble_test(first_images: dict):
    print(f"\n{'═'*60}")
    print(f"  Ensemble Prediction Test — first image per bracket")
    print(f"{'═'*60}\n")

    from ensemble import BracketEnsemble
    engine = BracketEnsemble(
        gnn_fp_path      = GNN_FP_PATH  if GNN_FP_PATH.exists()  else None,
        clip_fp_path     = CLIP_FP_PATH if CLIP_FP_PATH.exists() else None,
        resnet_ckpt_path = RESNET_CKPT  if RESNET_CKPT.exists()  else None,
        db_path          = DB_PATH,
        yolo_path        = YOLO_PATH,
    )

    for pn, img_path in sorted(first_images.items()):
        result     = engine.predict_from_image(str(img_path))
        results    = result.get('results', [])
        if results:
            top    = results[0]
            status = '✓' if top['part_id'] == pn else '✗'
            print(f"  {status} {pn} → predicted as {top['part_id']}"
                  f" at {top['confidence_pct']}% confidence")
        else:
            print(f"  ? {pn} → no result returned")


# ── MAIN ──────────────────────────────────────────────────────────────────────

def main():
    if not YOLO_PATH.exists():
        print(f"ERROR: YOLO weights not found at {YOLO_PATH}")
        print("  Run: yolo train ... name=train_final")
        return

    if not REAL_IMAGES_DIR.exists():
        print(f"ERROR: Real Images folder not found at {REAL_IMAGES_DIR}")
        return

    if not DB_PATH.exists():
        print(f"ERROR: brackets.json not found. Run: python run_pipeline.py build_db")
        return

    from ultralytics import YOLO
    model = YOLO(str(YOLO_PATH))

    first_images = run_detection_test(model)

    if first_images:
        run_ensemble_test(first_images)

    print(f"\n  Check runs/detect/test_real/ to visually verify bounding boxes")
    print(f"  Target: detection rate above 80% for demo brackets\n")


if __name__ == '__main__':
    main()
