"""
predict_meta.py — ARB Bracket Identification System
====================================================
Standalone prediction script with metadata.

Edit IMAGE_PATH and METADATA at the top of this file, then run:

    python predict_meta.py

Known test bracket metadata:
    4601064  : material=9002025,  thickness=2.5, mass=0.10
    3750590  : material=9002416B, thickness=1.6, mass=0.185
    3759365R : material=9002404,  thickness=3.0

Prints the full prediction result including:
    - Models used
    - YOLO detection status
    - Top-3 candidates with confidence and decision flags
    - Inference time
"""

import json
import time
from pathlib import Path

# ═══════════════════════════════════════════════════════════
#  EDIT THESE VALUES BEFORE RUNNING
# ═══════════════════════════════════════════════════════════

# Path to the bracket photo to identify
IMAGE_PATH = "test_bracket.jpg"

# Path to YOLO model weights (leave as-is if using default location)
YOLO_PATH = "models/yolo/bracket_detector_real/weights/best.pt"

# Metadata to boost identification accuracy.
# Provide whichever fields you know; all are optional.
# Set to {} to use visual matching only.
METADATA = {
    # Uncomment / edit one of these test brackets:

    # Test bracket 1: 4601064
    # "material_code": "9002025",
    # "thickness_mm": 2.5,
    # "mass_kg": 0.10,

    # Test bracket 2: 3750590
    "material_code": "9002416B",
    "thickness_mm": 1.6,
    "mass_kg": 0.185,

    # Test bracket 3: 3759365R
    # "material_code": "9002404",
    # "thickness_mm": 3.0,
}

# ═══════════════════════════════════════════════════════════


BASE_DIR   = Path(__file__).parent
DB_PATH    = BASE_DIR / "brackets.json"
GNN_FP     = BASE_DIR / "models" / "fingerprints.json"
CLIP_FP    = BASE_DIR / "models" / "clip_fingerprints.json"
RESNET_CKPT = BASE_DIR / "models" / "resnet_best.pt"


def main():
    # ── Validate inputs ───────────────────────────────────────────────────────
    img_path = Path(IMAGE_PATH)
    if not img_path.exists():
        print(f"ERROR: Image not found: {IMAGE_PATH}")
        print("  Edit IMAGE_PATH at the top of predict_meta.py")
        return

    if not DB_PATH.exists():
        print(f"ERROR: brackets.json not found at {DB_PATH}")
        print("  Run:  python run_pipeline.py build_db")
        return

    # ── Load engine ───────────────────────────────────────────────────────────
    from ensemble import BracketEnsemble

    yolo = Path(YOLO_PATH)

    print("Loading ensemble engine …")
    t0 = time.time()
    engine = BracketEnsemble(
        gnn_fp_path      = GNN_FP      if GNN_FP.exists()      else None,
        clip_fp_path     = CLIP_FP     if CLIP_FP.exists()     else None,
        resnet_ckpt_path = RESNET_CKPT if RESNET_CKPT.exists() else None,
        db_path          = DB_PATH,
        yolo_path        = yolo if yolo.exists() else None,
    )
    load_ms = round((time.time() - t0) * 1000, 1)
    print(f"Engine loaded in {load_ms} ms\n")

    # ── Run prediction ────────────────────────────────────────────────────────
    result = engine.predict_from_image(
        str(img_path),
        metadata=METADATA if METADATA else None,
    )

    results       = result.get("results", [])
    models_used   = result.get("models_used", [])
    yolo_detected = result.get("yolo_detected", False)
    inference_ms  = result.get("inference_ms", 0)
    needs_review  = result.get("needs_human_review", True)
    top_conf      = result.get("top_confidence", 0)

    # ── Pretty print result ───────────────────────────────────────────────────
    print("── PREDICTION RESULT ──")
    print(f"Image              : {IMAGE_PATH}")
    print(f"YOLO detected      : {yolo_detected}")
    print(f"Models used        : {models_used}")
    if METADATA:
        print(f"Metadata provided  : {json.dumps(METADATA)}")
    print(f"Inference          : {inference_ms} ms")
    print()

    for r in results:
        decision = "✓ AUTO-ACCEPT" if r["auto_accept"] else "⚠ FLAG"
        title    = r.get("title", "") or ""
        print(f"  Rank {r['rank']}: {r['part_id']:<16} {title:<40} {r['confidence_pct']}%  {decision}")

    if needs_review:
        print(f"\n  ⚠ FLAGGED FOR HUMAN REVIEW: Confidence {top_conf}% < 80.0%")
    else:
        print(f"\n  ✓ AUTO-ACCEPTED: {results[0]['part_id']} at {top_conf}%")

    total_ms = round((time.time() - t0) * 1000, 1)
    print(f"\nTotal time (inc. load): {total_ms} ms")


if __name__ == "__main__":
    main()
