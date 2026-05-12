"""
run_pipeline.py — ARB Bracket Identification System
====================================================
Master entry point for running all pipeline stages.

Stages:
    all         — run every stage in order (build_db → render → gen_yolo → train_gnn → gen_clip_fp → metrics)
    build_db    — parse STEP / STL / PDF files → brackets.json
    render      — render STL images for all brackets
    gen_yolo    — generate YOLO annotations and dataset.yaml
    train_gnn   — train GCN on STEP topology graphs → GNN fingerprints
    gen_clip_fp — encode all renders with pretrained CLIP ViT-B/32 → clip_fingerprints.json
    metrics     — generate Phase 1 + Phase 2 metrics report
    ensemble    — test ensemble fusion (dry-run, prints weights and model status)
    predict     — predict bracket ID from a single image

Usage:
    python run_pipeline.py                           # run all stages
    python run_pipeline.py build_db
    python run_pipeline.py render
    python run_pipeline.py gen_yolo
    python run_pipeline.py train_gnn
    python run_pipeline.py gen_clip_fp
    python run_pipeline.py metrics
    python run_pipeline.py predict --image path/to/bracket.jpg
    python run_pipeline.py predict --image path/to/bracket.jpg --meta '{"material_code":"9002416B","thickness_mm":1.6,"mass_kg":0.185}'
    python run_pipeline.py predict --image path/to/bracket.jpg --yolo models/yolo/bracket_detector_real/weights/best.pt
"""

import argparse
import json
import sys
import time
from pathlib import Path


# ── Stage implementations ─────────────────────────────────────────────────────

def stage_build_db():
    print("\n" + "═" * 60)
    print("  STAGE: build_db")
    print("═" * 60)
    from database_builder import build, DATA_DIR, OUTPUT_PATH
    build(DATA_DIR, OUTPUT_PATH)


def stage_render():
    print("\n" + "═" * 60)
    print("  STAGE: render")
    print("═" * 60)
    from stl_renderer import render_all_brackets
    render_all_brackets()


def stage_gen_yolo():
    print("\n" + "═" * 60)
    print("  STAGE: gen_yolo  (32-class bracket identification)")
    print("═" * 60)
    from stl_renderer import generate_yolo_annotations
    generate_yolo_annotations()


def stage_train_gnn():
    print("\n" + "═" * 60)
    print("  STAGE: train_gnn")
    print("═" * 60)
    from gnn_train import train
    train()


def stage_gen_clip_fp():
    print("\n" + "═" * 60)
    print("  STAGE: gen_clip_fp")
    print("  (Encoding all renders with pretrained CLIP ViT-B/32 — no training)")
    print("═" * 60)
    from vision_encoder import generate_fingerprints
    generate_fingerprints()


def stage_metrics():
    print("\n" + "═" * 60)
    print("  STAGE: metrics")
    print("═" * 60)
    from metrics_report import generate
    generate()


def stage_ensemble():
    """Dry-run: print model status and ensemble weights."""
    print("\n" + "═" * 60)
    print("  STAGE: ensemble (dry-run)")
    print("═" * 60)
    from ensemble import (BracketEnsemble, GNN_FP_PATH, CLIP_FP_PATH,
                          RESNET_CKPT_PATH, DB_PATH, YOLO_PATH,
                          GNN_WEIGHT, CLIP_WEIGHT, META_WEIGHT, YOLO_WEIGHT,
                          CONF_THRESHOLD)

    print(f"  Ensemble weights:")
    print(f"    YOLO26   : {YOLO_WEIGHT:.0%}")
    print(f"    CLIP     : {CLIP_WEIGHT:.0%}")
    print(f"    GNN      : {GNN_WEIGHT:.0%}")
    print(f"    Metadata : {META_WEIGHT:.0%}")
    print(f"  Confidence threshold: {CONF_THRESHOLD:.0%}")
    print()

    status = {
        "brackets.json":      DB_PATH.exists(),
        "GNN fingerprints":   GNN_FP_PATH.exists(),
        "CLIP fingerprints":  CLIP_FP_PATH.exists(),
        "YOLO weights":       YOLO_PATH.exists(),
    }
    for label, ok in status.items():
        icon = "✅" if ok else "❌"
        print(f"  {icon}  {label}")

    if DB_PATH.exists():
        engine = BracketEnsemble(yolo_path=YOLO_PATH if YOLO_PATH.exists() else None)
        print(f"\n  Engine initialised.  Brackets: {len(engine.part_numbers)}")


def stage_predict(image_path: str, meta_json: str | None, yolo_path: str | None):
    print("\n" + "═" * 60)
    print("  STAGE: predict")
    print("═" * 60)
    from ensemble import BracketEnsemble, YOLO_PATH as DEFAULT_YOLO

    if not image_path:
        print("ERROR: --image is required for the predict stage.")
        sys.exit(1)

    if not Path(image_path).exists():
        print(f"ERROR: image not found: {image_path}")
        sys.exit(1)

    metadata = None
    if meta_json:
        try:
            metadata = json.loads(meta_json)
        except json.JSONDecodeError as exc:
            print(f"ERROR: --meta is not valid JSON: {exc}")
            sys.exit(1)

    yolo = Path(yolo_path) if yolo_path else DEFAULT_YOLO

    t_start = time.time()
    engine = BracketEnsemble(yolo_path=yolo if yolo.exists() else None)
    t_load = round((time.time() - t_start) * 1000, 1)

    result = engine.predict_from_image(image_path, metadata=metadata)

    t_total = round((time.time() - t_start) * 1000, 1)

    # ── Pretty print ──────────────────────────────────────────────────────────
    print(f"\n── PREDICTION RESULT ──")
    print(f"Image         : {image_path}")
    print(f"YOLO detected : {result.get('yolo_detected', False)}")
    print(f"Models used   : {result.get('models_used', [])}")
    print(f"Inference     : {result.get('inference_ms')} ms")
    print()

    for r in result.get("results", []):
        decision = "✓ AUTO-ACCEPT" if r["auto_accept"] else "⚠ FLAG"
        print(f"  Rank {r['rank']}: {r['part_id']:<16} {r.get('title',''):<40} {r['confidence_pct']}%  {decision}")

    if result.get("needs_human_review"):
        top_conf = result.get("top_confidence", 0)
        print(f"\n  ⚠ FLAGGED FOR HUMAN REVIEW: Confidence {top_conf}% < 80.0%")

    print(f"\nTotal time: {t_total} ms")


# ── Argument parsing and dispatch ─────────────────────────────────────────────

STAGE_MAP = {
    "build_db":    stage_build_db,
    "render":      stage_render,
    "gen_yolo":    stage_gen_yolo,
    "train_gnn":   stage_train_gnn,
    "gen_clip_fp": stage_gen_clip_fp,
    "metrics":     stage_metrics,
    "ensemble":    stage_ensemble,
}

ALL_STAGES = ["build_db", "render", "gen_yolo", "train_gnn", "gen_clip_fp", "metrics"]


def main():
    parser = argparse.ArgumentParser(
        description="ARB Bracket Identification Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "stage",
        nargs="?",
        default="all",
        choices=list(STAGE_MAP.keys()) + ["all", "predict"],
        help="Pipeline stage to run (default: all)",
    )
    parser.add_argument("--image",  type=str, default=None, help="Image path (predict stage)")
    parser.add_argument("--meta",   type=str, default=None, help="Metadata JSON string (predict stage)")
    parser.add_argument("--yolo",   type=str, default=None, help="YOLO weights path (predict stage)")

    args = parser.parse_args()
    t0   = time.time()

    if args.stage == "predict":
        stage_predict(args.image, args.meta, args.yolo)
    elif args.stage == "all":
        print("\n╔══════════════════════════════════════════════════════╗")
        print("║      ARB Bracket ID — Full Pipeline Run              ║")
        print("╚══════════════════════════════════════════════════════╝")
        for stage_name in ALL_STAGES:
            STAGE_MAP[stage_name]()
    else:
        STAGE_MAP[args.stage]()

    elapsed = round(time.time() - t0, 1)
    print(f"\n✓ Done in {elapsed}s")


if __name__ == "__main__":
    main()
