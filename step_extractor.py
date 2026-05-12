"""
step_extractor.py — ARB Bracket Identification System
======================================================
Parses STEP AP203 files into face-adjacency graphs for GNN training.

No CAD library is required — pure text parsing of the STEP ASCII format.

Each face becomes a graph node with an 8-dimensional one-hot feature vector
encoding its surface type.  Two faces are adjacent if they share an edge
curve reference in the STEP file.

Output dict keys:
    n_faces         : int
    n_edges         : int
    entity_counts   : dict   (raw counts of every tracked entity type)
    face_features   : list[list[float]]   (n_faces × 8 one-hot vectors)
    adjacency_list  : list[tuple[int,int]]
    surface_ratios  : dict   (fraction of each surface type)

Standalone usage:
    python step_extractor.py path/to/bracket.STEP
"""

import re
import sys
import json
from pathlib import Path
from collections import defaultdict

# ── Surface / curve types tracked ──────────────────────────────────────────
SURFACE_TYPES = [
    "PLANE",
    "CYLINDRICAL_SURFACE",
    "CONICAL_SURFACE",
    "TOROIDAL_SURFACE",
    "B_SPLINE_SURFACE",
    "ADVANCED_FACE",          # catch-all for typed face entries
    "CIRCLE",
    "ELLIPSE",
]

CURVE_TYPES = [
    "CIRCLE",
    "ELLIPSE",
    "B_SPLINE_CURVE",
]

# Index lookup for one-hot encoding (SURFACE_TYPES list, 8 entries)
_SURFACE_IDX = {s: i for i, s in enumerate(SURFACE_TYPES)}


# ── Low-level helpers ───────────────────────────────────────────────────────

def _load_step_text(path: Path) -> str:
    """Read STEP file, collapse line continuations, return uppercase text."""
    raw = path.read_text(errors="replace")
    # STEP files sometimes split logical lines; rejoin
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    return text


def _iter_entities(text: str):
    """
    Yield (entity_id: int, entity_body: str) for every DATA section entity.
    Entity format:  #123 = SOME_TYPE(...);
    """
    # Match  #NNN=BODY;  (body may span lines — but we pre-join so single line is typical)
    pattern = re.compile(r"#(\d+)\s*=\s*([^;]+);", re.DOTALL)
    for m in pattern.finditer(text):
        yield int(m.group(1)), m.group(2).strip()


def _entity_type(body: str) -> str:
    """Return the leading keyword of an entity body, e.g. 'ADVANCED_FACE'."""
    m = re.match(r"([A-Z_][A-Z0-9_]*)", body.upper())
    return m.group(1) if m else ""


def _ref_ids(body: str):
    """Return all #NNN references found inside an entity body."""
    return [int(x) for x in re.findall(r"#(\d+)", body)]


# ── Main extraction logic ───────────────────────────────────────────────────

def extract(step_path: Path) -> dict:
    """
    Parse *step_path* and return the graph description dict.

    Parameters
    ----------
    step_path : Path
        Path to a .step / .STEP file.

    Returns
    -------
    dict with keys: n_faces, n_edges, entity_counts, face_features,
                    adjacency_list, surface_ratios
    """
    text = _load_step_text(step_path)

    # ── Pass 1: catalogue every entity ─────────────────────────────────────
    entities: dict[int, str] = {}          # id → body
    entity_types: dict[int, str] = {}      # id → type keyword
    entity_counts: dict[str, int] = defaultdict(int)

    for eid, body in _iter_entities(text):
        entities[eid] = body
        etype = _entity_type(body)
        entity_types[eid] = etype
        entity_counts[etype] += 1

    # ── Pass 2: collect ADVANCED_FACE nodes ────────────────────────────────
    # An ADVANCED_FACE entry looks like:
    #   #42 = ADVANCED_FACE('name',(#10,#11),#20,.T.);
    # The third argument (#20) is the underlying surface reference.
    face_ids: list[int] = []
    face_surface_type: dict[int, str] = {}   # face_id → surface keyword

    for eid, body in entities.items():
        if entity_types[eid] == "ADVANCED_FACE":
            face_ids.append(eid)
            # Find surface ref: last #NNN before the final .T./.F.
            refs = _ref_ids(body)
            surf_type = "ADVANCED_FACE"   # default
            if refs:
                # The surface ref is typically the last reference
                surf_ref = refs[-1]
                if surf_ref in entity_types:
                    candidate = entity_types[surf_ref]
                    if candidate in _SURFACE_IDX:
                        surf_type = candidate
            face_surface_type[eid] = surf_type

    face_ids.sort()
    face_index: dict[int, int] = {fid: i for i, fid in enumerate(face_ids)}
    n_faces = len(face_ids)

    # ── Pass 3: build face adjacency via shared edge-curve references ───────
    # EDGE_CURVE entities reference two vertices and a curve.
    # EDGE_LOOP / FACE_BOUND entities reference a list of ORIENTED_EDGEs
    # which reference EDGE_CURVEs.
    # Strategy: collect which edge_curves belong to which face, then two
    # faces sharing an edge_curve are adjacent.

    # Map edge_curve id → set of face ids
    edge_to_faces: dict[int, set[int]] = defaultdict(set)

    for fid in face_ids:
        body = entities[fid]
        # Traverse: ADVANCED_FACE → FACE_BOUND → EDGE_LOOP → ORIENTED_EDGE → EDGE_CURVE
        for ref in _ref_ids(body):
            if ref not in entity_types:
                continue
            if entity_types[ref] in ("FACE_BOUND", "FACE_OUTER_BOUND"):
                fb_body = entities[ref]
                for ref2 in _ref_ids(fb_body):
                    if ref2 not in entity_types:
                        continue
                    if entity_types[ref2] == "EDGE_LOOP":
                        el_body = entities[ref2]
                        for ref3 in _ref_ids(el_body):
                            if ref3 not in entity_types:
                                continue
                            if entity_types[ref3] == "ORIENTED_EDGE":
                                oe_body = entities[ref3]
                                for ref4 in _ref_ids(oe_body):
                                    if ref4 not in entity_types:
                                        continue
                                    if entity_types[ref4] == "EDGE_CURVE":
                                        edge_to_faces[ref4].add(fid)

    adjacency_set: set[tuple[int, int]] = set()
    for face_set in edge_to_faces.values():
        flist = sorted(face_set)
        for i in range(len(flist)):
            for j in range(i + 1, len(flist)):
                a, b = face_index.get(flist[i]), face_index.get(flist[j])
                if a is not None and b is not None:
                    adjacency_set.add((min(a, b), max(a, b)))

    adjacency_list = sorted(adjacency_set)
    n_edges = len(adjacency_list)

    # ── Pass 4: one-hot face features ──────────────────────────────────────
    face_features: list[list[float]] = []
    for fid in face_ids:
        stype = face_surface_type.get(fid, "ADVANCED_FACE")
        vec = [0.0] * 8
        idx = _SURFACE_IDX.get(stype, _SURFACE_IDX["ADVANCED_FACE"])
        vec[idx] = 1.0
        face_features.append(vec)

    # ── Pass 5: surface ratios ──────────────────────────────────────────────
    surface_counts: dict[str, int] = defaultdict(int)
    for fid in face_ids:
        surface_counts[face_surface_type.get(fid, "ADVANCED_FACE")] += 1

    surface_ratios = {
        k: round(v / n_faces, 4) if n_faces else 0.0
        for k, v in surface_counts.items()
    }

    # Final entity_counts only for tracked types
    tracked_counts = {
        t: entity_counts.get(t, 0)
        for t in SURFACE_TYPES + CURVE_TYPES + ["EDGE_CURVE", "FACE_BOUND",
                                                  "FACE_OUTER_BOUND", "EDGE_LOOP",
                                                  "ORIENTED_EDGE", "ADVANCED_FACE"]
    }

    return {
        "n_faces": n_faces,
        "n_edges": n_edges,
        "entity_counts": dict(tracked_counts),
        "face_features": face_features,
        "adjacency_list": adjacency_list,
        "surface_ratios": surface_ratios,
    }


# ── Standalone entry point ──────────────────────────────────────────────────

def main():
    if len(sys.argv) < 2:
        print("Usage: python step_extractor.py path/to/bracket.STEP")
        sys.exit(1)

    path = Path(sys.argv[1])
    if not path.exists():
        print(f"File not found: {path}")
        sys.exit(1)

    print(f"Parsing: {path}")
    result = extract(path)

    print(f"  Faces      : {result['n_faces']}")
    print(f"  Edges      : {result['n_edges']}")
    print(f"  Entity counts:")
    for k, v in result["entity_counts"].items():
        if v:
            print(f"    {k:<30} {v}")
    print(f"  Surface ratios:")
    for k, v in result["surface_ratios"].items():
        print(f"    {k:<30} {v:.2%}")

    out = path.with_suffix(".graph.json")
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\n  Graph saved → {out}")


if __name__ == "__main__":
    main()
