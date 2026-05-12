"""
database_builder.py — ARB Bracket Identification System
========================================================
Builds brackets.json — the master training database.

For each bracket it finds STEP, STL, and PDF files, extracts metadata and
topology data, assigns a class label, and records a quality score.

Quality score:
    3 = STEP + STL + PDF all present
    2 = one file type missing
    1 = two file types missing

DATA_DIR defaults to the 260414_Update/ folder next to this script.
Override with --data-dir if your files live elsewhere.

Usage:
    python database_builder.py
    python database_builder.py --data-dir /path/to/arb_files
"""

import argparse
import json
import sys
from pathlib import Path
from collections import defaultdict

from pdf_parser import parse_pdf, borrow_from_pair
from stl_filter import find_and_select
from step_extractor import extract as extract_step

_HERE = Path(__file__).parent

# ── CONFIGURATION ────────────────────────────────────────────────────────────

# Folder that contains your STEP / STL / PDF files.
DATA_DIR = _HERE / "260414_Update"

# Output path for the generated database.
OUTPUT_PATH = _HERE / "brackets.json"

# Minimum quality score to include in training (1, 2, or 3).
MIN_QUALITY = 2

# ── L/R PAIR CATALOGUE ──────────────────────────────────────────────────────
# Maps a part number to its L/R mirror partner for PDF borrowing.
# Format: { "partL": "partR", "partR": "partL", ... }
# Add entries here for all known L/R symmetric pairs.
CATALOGUE: dict[str, str] = {
    "3750371L": "3750371R",  "3750371R": "3750371L",
    "3750554L": "3750554R",  "3750554R": "3750554L",
    "3750555L": "3750555R",  "3750555R": "3750555L",
    "3751639L": "3751639R",  "3751639R": "3751639L",
    "3753261L": "3753261R",  "3753261R": "3753261L",
    "3753932L": "3753932R",  "3753932R": "3753932L",
    "3755060L": "3755060R",  "3755060R": "3755060L",
    "3759365L": "3759365R",  "3759365R": "3759365L",
    "3759698L": "3759698R",  "3759698R": "3759698L",
    "3759968L": "3759968R",  "3759968R": "3759968L",
    "6582530L": "6582530R",  "6582530R": "6582530L",
}

# ── MANUAL LABEL OVERRIDES ───────────────────────────────────────────────────
# If PDF extraction is garbled for specific part numbers, put correct values here.
# These override whatever the PDF parser returns.
# Format: { "PARTNUMBER": { "title": "...", "material_code": "...", ... } }
MANUAL_LABELS: dict[str, dict] = {
    # Example:
    # "4601064": {
    #     "title": "BRACKET REAR BUMPER LH",
    #     "material_code": "9002025",
    #     "thickness_mm": 2.5,
    #     "mass_kg": 0.10,
    # },
}


# ── File discovery helpers ───────────────────────────────────────────────────

def _find_file(directory: Path, part_number: str, extensions: tuple[str, ...]) -> Path | None:
    """Case-insensitive file search for given extensions."""
    for f in directory.iterdir():
        if f.suffix.lower() in extensions and f.stem.upper() == part_number.upper():
            return f
    return None


def _discover_part_numbers(data_dir: Path) -> list[str]:
    """
    Find unique part numbers by collecting all unique file stems in DATA_DIR.
    Returns sorted list of uppercase part numbers.
    """
    stems: set[str] = set()
    for f in data_dir.iterdir():
        if f.suffix.lower() in (".step", ".stl", ".pdf"):
            stems.add(f.stem.upper())
    return sorted(stems)


# ── Per-bracket processing ───────────────────────────────────────────────────

def process_bracket(part_number: str, data_dir: Path) -> dict | None:
    """
    Build the record for a single bracket.

    Returns None if the bracket is below MIN_QUALITY.
    """
    record: dict = {
        "part_number": part_number,
        "title": None,
        "material_code": None,
        "thickness_mm": None,
        "mass_kg": None,
        "finish": None,
        "step_path": None,
        "stl_path": None,
        "pdf_path": None,
        "step_entities": {},
        "quality": 0,
        "class_label": -1,
        "label_source": "none",
    }

    has_step = has_stl = has_pdf = False

    # ── STEP file ────────────────────────────────────────────────────────────
    step_path = _find_file(data_dir, part_number, (".step",))
    if step_path:
        has_step = True
        record["step_path"] = str(step_path)
        try:
            graph = extract_step(step_path)
            # Store lightweight summary (not full face_features — too large for JSON)
            record["step_entities"] = {
                "n_faces": graph["n_faces"],
                "n_edges": graph["n_edges"],
                "entity_counts": graph["entity_counts"],
                "surface_ratios": graph["surface_ratios"],
            }
        except Exception as exc:
            print(f"  [STEP] WARNING: {part_number}: {exc}")

    # ── STL file ─────────────────────────────────────────────────────────────
    stl_info = find_and_select(data_dir, part_number=part_number)
    if stl_info:
        has_stl = True
        record["stl_path"] = str(stl_info["stl_path"])
        record["stl_surface_area_mm2"] = stl_info["surface_area_mm2"]
        record["stl_n_triangles"] = stl_info["n_triangles"]
        record["stl_bounding_box"] = stl_info["bounding_box"]

    # ── PDF file ─────────────────────────────────────────────────────────────
    pdf_path = _find_file(data_dir, part_number, (".pdf",))

    if pdf_path:
        has_pdf = True
        record["pdf_path"] = str(pdf_path)
        meta = parse_pdf(pdf_path, part_number=part_number)
        record.update({
            "title":         meta.get("title"),
            "material_code": meta.get("material_code"),
            "thickness_mm":  meta.get("thickness_mm"),
            "mass_kg":       meta.get("mass_kg"),
            "finish":        meta.get("finish"),
            "label_source":  meta.get("label_source", "pdf"),
        })
    else:
        # Attempt L/R mirror borrow
        borrowed = borrow_from_pair(part_number, CATALOGUE, data_dir)
        if borrowed:
            has_pdf = True   # counts as having metadata
            record.update({
                "title":         borrowed.get("title"),
                "material_code": borrowed.get("material_code"),
                "thickness_mm":  borrowed.get("thickness_mm"),
                "mass_kg":       borrowed.get("mass_kg"),
                "finish":        borrowed.get("finish"),
                "label_source":  "borrowed_pdf",
            })

    # ── Manual label overrides ────────────────────────────────────────────────
    if part_number.upper() in MANUAL_LABELS:
        overrides = MANUAL_LABELS[part_number.upper()]
        record.update(overrides)
        record["label_source"] = "manual"

    # ── Quality score ─────────────────────────────────────────────────────────
    quality = int(has_step) + int(has_stl) + int(has_pdf)
    record["quality"] = quality

    if quality < MIN_QUALITY:
        return None

    return record


# ── Main builder ─────────────────────────────────────────────────────────────

def build(data_dir: Path, output_path: Path):
    if not data_dir.exists():
        print(f"ERROR: DATA_DIR does not exist: {data_dir}")
        sys.exit(1)

    part_numbers = _discover_part_numbers(data_dir)
    print(f"\nFound {len(part_numbers)} unique part numbers in {data_dir}\n")

    records: list[dict] = []
    skipped = 0
    quality_counts: dict[int, int] = defaultdict(int)

    for i, pn in enumerate(part_numbers, 1):
        print(f"[{i:>4}/{len(part_numbers)}] {pn}")
        rec = process_bracket(pn, data_dir)
        if rec is None:
            print(f"  → SKIPPED (quality < {MIN_QUALITY})")
            skipped += 1
            continue
        quality_counts[rec["quality"]] += 1
        records.append(rec)

    # Assign sequential class labels only to brackets that have an STL file.
    # Brackets without STL get class_label = -1 and are excluded from YOLO training.
    records.sort(key=lambda r: r["part_number"])
    idx = 0
    for rec in records:
        if rec.get("stl_path"):
            rec["class_label"] = idx
            idx += 1
        else:
            rec["class_label"] = -1

    # Write output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(records, f, indent=2, default=str)

    # ── Summary ───────────────────────────────────────────────────────────────
    total = len(records)
    print(f"\n{'═'*50}")
    print(f"  Brackets written  : {total}")
    print(f"  Skipped           : {skipped}")
    print(f"  Quality 3/3       : {quality_counts[3]}")
    print(f"  Quality 2/3       : {quality_counts[2]}")
    print(f"  Quality 1/3       : {quality_counts[1]}")
    print(f"  Output            : {output_path}")
    print(f"{'═'*50}\n")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Build ARB brackets.json database")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATA_DIR,
        help=f"Path to arb_files/ folder (default: {DATA_DIR})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_PATH,
        help=f"Output JSON path (default: {OUTPUT_PATH})",
    )
    args = parser.parse_args()
    build(args.data_dir, args.output)


if __name__ == "__main__":
    main()
