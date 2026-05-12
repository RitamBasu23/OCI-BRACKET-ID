"""
stl_filter.py — ARB Bracket Identification System
==================================================
Selects the main structural STL from a multi-part assembly folder.

Many ARB bracket kits ship as multiple STL files:
    • The main bracket (structural, large)
    • Weld nuts, bolts, washers (fasteners, very small)

This module:
    1. Reads each STL to measure surface area via the cross-product formula.
    2. Flags any STL with surface_area < FASTENER_THRESHOLD_MM2 as a fastener.
    3. From the remaining STLs, picks the largest by file size.

Surface area formula for a triangle mesh:
    For each triangle with vertices A, B, C:
        area = 0.5 × ||(B - A) × (C - A)||

Returns a dict with:
    stl_path        : Path  — selected STL file
    surface_area_mm2: float
    n_triangles     : int
    bounding_box    : dict  {min_x, max_x, min_y, max_y, min_z, max_z, size_x, size_y, size_z}

Standalone usage:
    python stl_filter.py path/to/assembly/
    python stl_filter.py path/to/single.stl
"""

import struct
import sys
import json
from pathlib import Path
from typing import Optional

import numpy as np

# Surface area threshold below which an STL is classified as a fastener
FASTENER_THRESHOLD_MM2 = 1_000.0   # mm²


# ── Binary STL reading ──────────────────────────────────────────────────────

def _read_binary_stl(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """
    Read a binary STL file.

    Returns
    -------
    normals  : (N, 3) float32
    vertices : (N, 3, 3) float32  — N triangles, 3 vertices each, XYZ
    """
    data = path.read_bytes()
    # Binary STL: 80-byte header + 4-byte count + N × 50 bytes
    if len(data) < 84:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3, 3), dtype=np.float32)

    n_triangles = struct.unpack_from("<I", data, 80)[0]
    expected = 84 + n_triangles * 50
    if len(data) < expected:
        # Corrupt or ASCII STL — fall back to trimesh
        return _read_via_trimesh(path)

    normals = np.zeros((n_triangles, 3), dtype=np.float32)
    vertices = np.zeros((n_triangles, 3, 3), dtype=np.float32)

    offset = 84
    for i in range(n_triangles):
        normals[i] = struct.unpack_from("<3f", data, offset)
        offset += 12
        vertices[i, 0] = struct.unpack_from("<3f", data, offset)
        offset += 12
        vertices[i, 1] = struct.unpack_from("<3f", data, offset)
        offset += 12
        vertices[i, 2] = struct.unpack_from("<3f", data, offset)
        offset += 12
        offset += 2   # attribute byte count

    return normals, vertices


def _read_via_trimesh(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Fallback: use trimesh to load ASCII or malformed STL."""
    try:
        import trimesh
        mesh = trimesh.load(str(path), force="mesh")
        faces = mesh.faces
        verts = mesh.vertices
        tris = verts[faces]   # (N, 3, 3)
        normals = np.zeros((len(tris), 3), dtype=np.float32)
        return normals, tris.astype(np.float32)
    except Exception:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3, 3), dtype=np.float32)


def _is_ascii_stl(path: Path) -> bool:
    try:
        head = path.read_bytes()[:6]
        return head[:5] == b"solid" and not head[5:6].isdigit()
    except Exception:
        return False


def compute_surface_area(path: Path) -> tuple[float, int, np.ndarray]:
    """
    Compute surface area (mm²), triangle count, and all vertex positions.

    Returns
    -------
    surface_area_mm2 : float
    n_triangles      : int
    all_vertices     : (N*3, 3) array of all vertex positions
    """
    if _is_ascii_stl(path):
        _, vertices = _read_via_trimesh(path)
    else:
        _, vertices = _read_binary_stl(path)

    if vertices.shape[0] == 0:
        return 0.0, 0, np.zeros((0, 3), dtype=np.float32)

    # Cross-product area formula
    AB = vertices[:, 1, :] - vertices[:, 0, :]
    AC = vertices[:, 2, :] - vertices[:, 0, :]
    cross = np.cross(AB, AC)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    surface_area = float(np.sum(areas))
    n_triangles = vertices.shape[0]
    all_verts = vertices.reshape(-1, 3)

    return surface_area, n_triangles, all_verts


def _bounding_box(all_vertices: np.ndarray) -> dict:
    if all_vertices.shape[0] == 0:
        return {}
    mins = all_vertices.min(axis=0)
    maxs = all_vertices.max(axis=0)
    size = maxs - mins
    return {
        "min_x": round(float(mins[0]), 3), "max_x": round(float(maxs[0]), 3),
        "min_y": round(float(mins[1]), 3), "max_y": round(float(maxs[1]), 3),
        "min_z": round(float(mins[2]), 3), "max_z": round(float(maxs[2]), 3),
        "size_x": round(float(size[0]), 3),
        "size_y": round(float(size[1]), 3),
        "size_z": round(float(size[2]), 3),
    }


# ── Selection logic ─────────────────────────────────────────────────────────

def select_structural_stl(stl_paths: list[Path]) -> Optional[dict]:
    """
    From a list of STL paths, return info dict for the main structural part.

    Parameters
    ----------
    stl_paths : list of Path objects pointing to STL files.

    Returns
    -------
    dict with keys: stl_path, surface_area_mm2, n_triangles, bounding_box
    or None if no suitable STL found.
    """
    if not stl_paths:
        return None

    candidates = []
    for p in stl_paths:
        sa, n_tri, all_verts = compute_surface_area(p)
        is_fastener = sa < FASTENER_THRESHOLD_MM2
        candidates.append({
            "path": p,
            "surface_area": sa,
            "n_triangles": n_tri,
            "all_vertices": all_verts,
            "file_size": p.stat().st_size,
            "is_fastener": is_fastener,
        })
        print(f"  STL: {p.name:<40} SA={sa:>10.1f} mm²  {'FASTENER' if is_fastener else 'structural'}")

    structural = [c for c in candidates if not c["is_fastener"]]

    if not structural:
        # All are fasteners — pick largest as last resort
        print("  WARNING: all STLs below fastener threshold; picking largest by file size")
        structural = candidates

    # Pick largest by file size (correlates well with structural complexity)
    best = max(structural, key=lambda c: c["file_size"])

    return {
        "stl_path": best["path"],
        "surface_area_mm2": round(best["surface_area"], 2),
        "n_triangles": best["n_triangles"],
        "bounding_box": _bounding_box(best["all_vertices"]),
    }


def find_and_select(search_dir: Path, part_number: Optional[str] = None) -> Optional[dict]:
    """
    Search *search_dir* for all STL files (optionally filtered by part_number)
    and return the structural one.

    Parameters
    ----------
    search_dir   : Directory to search.
    part_number  : If given, only consider files whose stem matches (case-insensitive).
    """
    if search_dir.is_file():
        # Called with a single STL path
        stl_paths = [search_dir]
    else:
        stl_paths = list(search_dir.glob("*.stl")) + list(search_dir.glob("*.STL"))
        if part_number:
            stl_paths = [
                p for p in stl_paths
                if p.stem.upper() == part_number.upper()
                or p.stem.upper().startswith(part_number.upper() + "_")
                or p.stem.upper().startswith(part_number.upper() + "-")
            ]

    if not stl_paths:
        return None

    return select_structural_stl(stl_paths)


# ── Standalone entry point ──────────────────────────────────────────────────

def main():
    if len(sys.argv) < 2:
        print("Usage: python stl_filter.py path/to/assembly/  OR  path/to/bracket.stl")
        sys.exit(1)

    target = Path(sys.argv[1])
    if not target.exists():
        print(f"Path not found: {target}")
        sys.exit(1)

    print(f"Scanning: {target}")
    result = find_and_select(target)

    if result is None:
        print("No STL files found.")
        sys.exit(1)

    print(f"\n── Selected structural STL ──")
    print(f"  File           : {result['stl_path'].name}")
    print(f"  Surface area   : {result['surface_area_mm2']:.2f} mm²")
    print(f"  Triangles      : {result['n_triangles']}")
    bb = result["bounding_box"]
    if bb:
        print(f"  Bounding box   : {bb['size_x']:.1f} × {bb['size_y']:.1f} × {bb['size_z']:.1f} mm")

    # Serialise for JSON (Path → str)
    out = dict(result)
    out["stl_path"] = str(result["stl_path"])
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
