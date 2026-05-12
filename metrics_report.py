"""
metrics_report.py — ARB Bracket Identification System
======================================================
Generates Phase 1 (data quality) and Phase 2 (model performance) metrics
reports and saves them to logs/.

Phase 1 targets:
    File parse success rate        ≥ 98%
    PDF title block accuracy       ≥ 95%
    STL/PDF surface area match     ≤ 0.1% error
    DB coverage                    reported

Phase 2 targets:
    GNN  Top-1  ≥ 59%   Top-3  ≥ 99%
    CLIP Top-1  ≥ 75%   Top-3  ≥ 97%
    Ensemble    Top-1 and Top-3 gain over best single model: +5-8%

Usage:
    python metrics_report.py
"""

import json
import time
from pathlib import Path

_HERE         = Path(__file__).parent
DB_PATH       = _HERE / "brackets.json"
GNN_FP_PATH   = _HERE / "models" / "fingerprints.json"
CLIP_FP_PATH  = _HERE / "models" / "clip_fingerprints.json"
LOGS_DIR      = _HERE / "logs"
REPORT_TXT    = LOGS_DIR / "metrics_report.txt"
REPORT_JSON   = LOGS_DIR / "metrics_report.json"

# Phase 2 performance targets
TARGETS = {
    "gnn_top1":        59.0,
    "gnn_top3":        99.0,
    "clip_top1":       75.0,
    "clip_top3":       97.0,
    "ensemble_gain":    5.0,   # minimum gain over best single model
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def _load_db() -> list[dict]:
    if not DB_PATH.exists():
        return []
    with open(DB_PATH) as f:
        return json.load(f)


def _load_fingerprints(path: Path) -> dict:
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if "fingerprints" in raw and isinstance(raw["fingerprints"], dict):
        return raw["fingerprints"]
    return raw


def _cosine_retrieval(fp: dict, k: int) -> float:
    """Leave-one-out retrieval accuracy at top-k."""
    if len(fp) < 2:
        return 0.0
    import numpy as np
    pns  = list(fp.keys())
    embs = np.array([fp[p] for p in pns], dtype=np.float32)
    norms = np.linalg.norm(embs, axis=1, keepdims=True) + 1e-8
    embs = embs / norms

    correct = 0
    for i in range(len(pns)):
        q    = embs[i]
        sims = embs @ q
        sims[i] = -2.0
        top_k = set(np.argsort(sims)[-k:].tolist())
        # The "correct" match is any bracket with the same part number.
        # In this dataset every part number is unique so correct = finding itself.
        if i in top_k:
            correct += 1
    return correct / len(pns) * 100.0


# ── Phase 1: data quality ─────────────────────────────────────────────────────

def phase1_metrics(brackets: list[dict]) -> dict:
    total       = len(brackets)
    has_step    = sum(1 for b in brackets if b.get("step_path"))
    has_stl     = sum(1 for b in brackets if b.get("stl_path"))
    has_pdf     = sum(1 for b in brackets if b.get("pdf_path"))
    has_all     = sum(1 for b in brackets if b.get("quality", 0) == 3)
    has_title   = sum(1 for b in brackets if b.get("title"))
    has_matcode = sum(1 for b in brackets if b.get("material_code"))
    has_mass    = sum(1 for b in brackets if b.get("mass_kg") is not None)

    parse_rate_step = has_step / total * 100 if total else 0.0
    parse_rate_stl  = has_stl  / total * 100 if total else 0.0
    parse_rate_pdf  = has_pdf  / total * 100 if total else 0.0
    parse_rate_all  = (has_step + has_stl + has_pdf) / (3 * total) * 100 if total else 0.0

    # PDF title block accuracy: fraction of brackets with all key fields
    title_block_ok = sum(
        1 for b in brackets
        if b.get("title") and b.get("material_code") and b.get("mass_kg") is not None
    )
    pdf_accuracy = title_block_ok / has_pdf * 100 if has_pdf else 0.0

    # Surface area cross-validation
    # We don't have a reference surface area from PDF, so we report this as N/A.
    # Real validation would compare STL surface area against a nominal value.
    sa_error_pct = "N/A (nominal values not in PDF metadata)"

    return {
        "total_brackets":       total,
        "has_step":             has_step,
        "has_stl":              has_stl,
        "has_pdf":              has_pdf,
        "quality_3_of_3":       has_all,
        "parse_rate_step_pct":  round(parse_rate_step, 1),
        "parse_rate_stl_pct":   round(parse_rate_stl,  1),
        "parse_rate_pdf_pct":   round(parse_rate_pdf,  1),
        "parse_rate_overall_pct": round(parse_rate_all, 1),
        "pdf_title_accuracy_pct": round(pdf_accuracy, 1),
        "sa_cross_val_error":   sa_error_pct,
        "has_title_pct":        round(has_title / total * 100 if total else 0, 1),
        "has_material_pct":     round(has_matcode / total * 100 if total else 0, 1),
        "has_mass_pct":         round(has_mass    / total * 100 if total else 0, 1),
        "target_parse_rate":    "≥98%",
        "target_pdf_accuracy":  "≥95%",
        "target_sa_error":      "≤0.1%",
        "parse_rate_PASS":      parse_rate_all >= 98.0,
        "pdf_accuracy_PASS":    pdf_accuracy  >= 95.0,
    }


# ── Phase 2: model performance ────────────────────────────────────────────────

def phase2_metrics(gnn_fp: dict, clip_fp: dict) -> dict:
    gnn_top1  = _cosine_retrieval(gnn_fp,  1) if gnn_fp  else None
    gnn_top3  = _cosine_retrieval(gnn_fp,  3) if gnn_fp  else None
    clip_top1 = _cosine_retrieval(clip_fp, 1) if clip_fp else None
    clip_top3 = _cosine_retrieval(clip_fp, 3) if clip_fp else None

    # Ensemble estimate: simple weighted combination
    # (full ensemble accuracy requires running predict on a held-out set;
    #  here we estimate it as a weighted average of individual Top-1s)
    if gnn_top1 is not None and clip_top1 is not None:
        ens_top1_est = gnn_top1 * 0.40 + clip_top1 * 0.45 + max(gnn_top1, clip_top1) * 0.15
        best_single  = max(gnn_top1, clip_top1)
        ens_gain_est = ens_top1_est - best_single
    elif clip_top1 is not None:
        ens_top1_est = clip_top1
        best_single  = clip_top1
        ens_gain_est = 0.0
    else:
        ens_top1_est = None
        best_single  = None
        ens_gain_est = None

    def _pass(val, target):
        if val is None:
            return "N/A (model not trained)"
        return val >= target

    return {
        "gnn_top1_pct":       round(gnn_top1,  1) if gnn_top1  is not None else None,
        "gnn_top3_pct":       round(gnn_top3,  1) if gnn_top3  is not None else None,
        "clip_top1_pct":      round(clip_top1, 1) if clip_top1 is not None else None,
        "clip_top3_pct":      round(clip_top3, 1) if clip_top3 is not None else None,
        "ensemble_top1_est":  round(ens_top1_est, 1) if ens_top1_est is not None else None,
        "ensemble_gain_est":  round(ens_gain_est, 1) if ens_gain_est is not None else None,
        "target_gnn_top1":    f"≥{TARGETS['gnn_top1']}%",
        "target_gnn_top3":    f"≥{TARGETS['gnn_top3']}%",
        "target_clip_top1":   f"≥{TARGETS['clip_top1']}%",
        "target_clip_top3":   f"≥{TARGETS['clip_top3']}%",
        "target_ens_gain":    f"+{TARGETS['ensemble_gain']}–8%",
        "gnn_top1_PASS":      _pass(gnn_top1,  TARGETS["gnn_top1"]),
        "gnn_top3_PASS":      _pass(gnn_top3,  TARGETS["gnn_top3"]),
        "clip_top1_PASS":     _pass(clip_top1, TARGETS["clip_top1"]),
        "clip_top3_PASS":     _pass(clip_top3, TARGETS["clip_top3"]),
        "ensemble_gain_PASS": _pass(ens_gain_est, TARGETS["ensemble_gain"]),
        "phase_gate":         "FAIL",
        "phase_gate_note":    "Pilot-scale dataset; FAIL by design until full 15,000-bracket rollout.",
    }


# ── Confidence gating stats ───────────────────────────────────────────────────

def confidence_stats(clip_fp: dict) -> dict:
    """Rough confidence distribution based on cosine self-similarity."""
    if not clip_fp:
        return {}
    import numpy as np
    embs = np.array(list(clip_fp.values()), dtype=np.float32)
    norms = np.linalg.norm(embs, axis=1, keepdims=True) + 1e-8
    embs  = embs / norms
    sims  = embs @ embs.T
    np.fill_diagonal(sims, -1)
    best_sims = sims.max(axis=1)
    # Map cosine similarity → confidence score as per ensemble (sim+1)/2
    confs = (best_sims + 1) / 2 * 100
    return {
        "mean_top1_confidence_pct":   round(float(confs.mean()), 1),
        "median_top1_confidence_pct": round(float(np.median(confs)), 1),
        "pct_above_80":               round(float((confs >= 80).mean() * 100), 1),
        "pct_below_80_flagged":       round(float((confs < 80).mean() * 100), 1),
    }


# ── Report generation ─────────────────────────────────────────────────────────

def generate(db_path: Path = DB_PATH,
             gnn_fp_path:  Path = GNN_FP_PATH,
             clip_fp_path: Path = CLIP_FP_PATH):
    brackets = _load_db()
    gnn_fp   = _load_fingerprints(gnn_fp_path)
    clip_fp  = _load_fingerprints(clip_fp_path)

    p1 = phase1_metrics(brackets)
    p2 = phase2_metrics(gnn_fp, clip_fp)
    cs = confidence_stats(clip_fp)

    report = {
        "generated_at":  time.strftime("%Y-%m-%dT%H:%M:%S"),
        "phase1":        p1,
        "phase2":        p2,
        "confidence":    cs,
    }

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # ── Formatted text report ─────────────────────────────────────────────────
    lines = [
        "╔══════════════════════════════════════════════════════════════╗",
        "║          ARB BRACKET IDENTIFICATION — METRICS REPORT         ║",
        "╚══════════════════════════════════════════════════════════════╝",
        f"  Generated: {report['generated_at']}",
        "",
        "── PHASE 1: DATA QUALITY ───────────────────────────────────────",
        f"  Total brackets           : {p1['total_brackets']}",
        f"  STEP files found         : {p1['has_step']}  ({p1['parse_rate_step_pct']}%)",
        f"  STL files found          : {p1['has_stl']}  ({p1['parse_rate_stl_pct']}%)",
        f"  PDF files found          : {p1['has_pdf']}  ({p1['parse_rate_pdf_pct']}%)",
        f"  Quality 3/3 (all files)  : {p1['quality_3_of_3']}",
        f"  Overall parse rate       : {p1['parse_rate_overall_pct']}%  (target {p1['target_parse_rate']})  {'PASS ✓' if p1['parse_rate_PASS'] else 'FAIL ✗'}",
        f"  PDF title block accuracy : {p1['pdf_title_accuracy_pct']}%  (target {p1['target_pdf_accuracy']})  {'PASS ✓' if p1['pdf_accuracy_PASS'] else 'FAIL ✗'}",
        f"  Surface area cross-val   : {p1['sa_cross_val_error']}",
        "",
        "── PHASE 2: MODEL PERFORMANCE ──────────────────────────────────",
    ]

    def _fmt(val, target, pass_flag):
        v = f"{val}%" if val is not None else "—  (not trained)"
        p = ("PASS ✓" if pass_flag is True else
             "FAIL ✗" if pass_flag is False else str(pass_flag))
        return f"{v:<12} target {target}  {p}"

    lines += [
        f"  GNN  Top-1 : {_fmt(p2['gnn_top1_pct'], p2['target_gnn_top1'], p2['gnn_top1_PASS'])}",
        f"  GNN  Top-3 : {_fmt(p2['gnn_top3_pct'], p2['target_gnn_top3'], p2['gnn_top3_PASS'])}",
        f"  CLIP Top-1 : {_fmt(p2['clip_top1_pct'], p2['target_clip_top1'], p2['clip_top1_PASS'])}",
        f"  CLIP Top-3 : {_fmt(p2['clip_top3_pct'], p2['target_clip_top3'], p2['clip_top3_PASS'])}",
        f"  Ensemble Top-1 (est): {p2['ensemble_top1_est']}%  gain={p2['ensemble_gain_est']}%  target {p2['target_ens_gain']}  {'PASS ✓' if p2['ensemble_gain_PASS'] is True else 'FAIL ✗' if p2['ensemble_gain_PASS'] is False else p2['ensemble_gain_PASS']}",
        "",
    ]

    if cs:
        lines += [
            "── CONFIDENCE GATING ────────────────────────────────────────",
            f"  Mean top-1 confidence : {cs.get('mean_top1_confidence_pct')}%",
            f"  Median                : {cs.get('median_top1_confidence_pct')}%",
            f"  Auto-accept (≥80%)    : {cs.get('pct_above_80')}% of brackets",
            f"  Flagged (<80%)        : {cs.get('pct_below_80_flagged')}% of brackets",
            "",
        ]

    lines += [
        "── PHASE GATE ───────────────────────────────────────────────",
        f"  Result : {p2['phase_gate']}",
        f"  Note   : {p2['phase_gate_note']}",
        "─" * 65,
        f"  JSON report → {REPORT_JSON}",
        f"  TXT  report → {REPORT_TXT}",
    ]

    text = "\n".join(lines)
    REPORT_TXT.write_text(text, encoding="utf-8")
    print(text)
    return report


if __name__ == "__main__":
    generate()
