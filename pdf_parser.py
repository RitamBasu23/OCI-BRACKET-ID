"""
pdf_parser.py — ARB Bracket Identification System
==================================================
Extracts engineering drawing metadata from ARB PDF title blocks.

Handles two PDF templates:
    • Standard ARB template  — fields laid out in a consistent title block
    • Jeep / legacy template — older layout, different field names/positions

Key fields extracted:
    part_number, title, material_code, thickness_mm, mass_kg, finish, label_source

Material string parsing example:
    "9002416B 1.6mm STEEL"  →  material_code="9002416B", thickness_mm=1.6

L/R pair borrowing:
    If a PDF is missing for part 3750554L, the parser attempts to borrow
    metadata from 3750554R (geometry is mirrored; title block is identical).

Standalone usage:
    python pdf_parser.py path/to/drawing.pdf
    python pdf_parser.py          # runs self-test on any PDF in current dir
"""

import re
import sys
import json
from pathlib import Path
from typing import Optional

try:
    import pdfplumber
except ImportError:
    pdfplumber = None  # type: ignore


# ── Regex patterns ──────────────────────────────────────────────────────────

_RE_PART_NO      = re.compile(r"PART\s*N[Oo]\.?\s*[:\-]?\s*([A-Z0-9\-]+)", re.I)
_RE_MASS_LABEL   = re.compile(r"MASS\s*[\(\[]?kg[\)\]]?\s*[:\-]?\s*([\d.]+)", re.I)
_RE_MASS_BARE    = re.compile(r"\bMASS\b[^\d]*([\d]+\.[\d]+)\s*kg", re.I)
_RE_MATERIAL     = re.compile(r"MATERIAL\s*[:\-]?\s*(.+?)(?:\n|$)", re.I)
_RE_FINISH       = re.compile(r"FINISH\s*[:\-]?\s*(.+?)(?:\n|$)", re.I)
_RE_SCALE        = re.compile(r"SCALE\s*[:\-]?\s*([\d:.]+)", re.I)
_RE_THICKNESS    = re.compile(r"([\d]+\.?[\d]*)\s*mm", re.I)
_RE_MAT_CODE     = re.compile(r"\b([0-9]{7}[A-Z]?)\b")
_RE_TITLE        = re.compile(r"TITLE\s*[:\-]?\s*(.+?)(?:\n|PART|MATERIAL|FINISH|$)", re.I | re.DOTALL)


def _clean(s: str) -> str:
    """Strip excess whitespace."""
    return " ".join(s.split()).strip()


def _parse_material(raw: str) -> tuple[Optional[str], Optional[float]]:
    """
    Extract material_code and thickness_mm from a raw material string.

    Examples:
        "9002416B 1.6mm STEEL"       → ("9002416B", 1.6)
        "9002025  2.5 mm  STEEL"     → ("9002025",  2.5)
        "STEEL GRADE 350"            → (None, None)
    """
    code: Optional[str] = None
    thickness: Optional[float] = None

    m = _RE_MAT_CODE.search(raw)
    if m:
        code = m.group(1)

    m2 = _RE_THICKNESS.search(raw)
    if m2:
        try:
            thickness = float(m2.group(1))
        except ValueError:
            pass

    return code, thickness


def _parse_mass(text: str) -> Optional[float]:
    """Extract mass (kg) from raw text using multiple patterns."""
    for pat in (_RE_MASS_LABEL, _RE_MASS_BARE):
        m = pat.search(text)
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                pass
    return None


# ── Template parsers ────────────────────────────────────────────────────────

def _parse_standard_template(words_by_bbox: list[dict]) -> dict:
    """
    Parse a standard ARB title block.

    pdfplumber returns word dicts with keys: text, x0, y0, x1, y1.
    We reconstruct lines by grouping on y-coordinate proximity.
    """
    # Sort by top-y then left-x
    sorted_words = sorted(words_by_bbox, key=lambda w: (round(w["top"] / 5) * 5, w["x0"]))

    # Group into lines
    lines: list[str] = []
    current_line: list[str] = []
    last_top = None

    for w in sorted_words:
        top = round(w["top"] / 5) * 5
        if last_top is None or abs(top - last_top) < 8:
            current_line.append(w["text"])
        else:
            if current_line:
                lines.append(" ".join(current_line))
            current_line = [w["text"]]
        last_top = top
    if current_line:
        lines.append(" ".join(current_line))

    full_text = "\n".join(lines)

    result: dict = {
        "part_number": None,
        "title": None,
        "material_code": None,
        "thickness_mm": None,
        "mass_kg": None,
        "finish": None,
    }

    # Part number
    m = _RE_PART_NO.search(full_text)
    if m:
        result["part_number"] = _clean(m.group(1))

    # Title — look for "TITLE" label and grab next meaningful line
    m = _RE_TITLE.search(full_text)
    if m:
        raw_title = _clean(m.group(1))
        if raw_title and len(raw_title) > 2:
            result["title"] = raw_title

    # Material
    m = _RE_MATERIAL.search(full_text)
    if m:
        raw_mat = _clean(m.group(1))
        code, thickness = _parse_material(raw_mat)
        result["material_code"] = code
        result["thickness_mm"] = thickness

    # Finish
    m = _RE_FINISH.search(full_text)
    if m:
        result["finish"] = _clean(m.group(1))

    # Mass
    result["mass_kg"] = _parse_mass(full_text)

    return result


def _parse_jeep_template(page_text: str) -> dict:
    """
    Fallback parser for older Jeep / special layout PDFs.
    Uses raw page text instead of bounding-box words.
    """
    result: dict = {
        "part_number": None,
        "title": None,
        "material_code": None,
        "thickness_mm": None,
        "mass_kg": None,
        "finish": None,
    }

    # Jeep drawings sometimes label the part number as "DWG NO" or "ITEM"
    for pat in (
        re.compile(r"DWG\s*NO\.?\s*[:\-]?\s*([A-Z0-9\-]+)", re.I),
        re.compile(r"ITEM\s*NO\.?\s*[:\-]?\s*([A-Z0-9\-]+)", re.I),
        _RE_PART_NO,
    ):
        m = pat.search(page_text)
        if m:
            result["part_number"] = _clean(m.group(1))
            break

    # Title — look for DESCRIPTION label
    for pat in (
        re.compile(r"DESCRIPTION\s*[:\-]?\s*(.+?)(?:\n|PART|MAT|$)", re.I | re.DOTALL),
        _RE_TITLE,
    ):
        m = pat.search(page_text)
        if m:
            raw = _clean(m.group(1))
            if raw and len(raw) > 2:
                result["title"] = raw
                break

    # Material
    m = _RE_MATERIAL.search(page_text)
    if m:
        raw_mat = _clean(m.group(1))
        code, thickness = _parse_material(raw_mat)
        result["material_code"] = code
        result["thickness_mm"] = thickness

    result["mass_kg"] = _parse_mass(page_text)

    m = _RE_FINISH.search(page_text)
    if m:
        result["finish"] = _clean(m.group(1))

    return result


# ── Public API ───────────────────────────────────────────────────────────────

def parse_pdf(pdf_path: Path, part_number: Optional[str] = None) -> dict:
    """
    Extract title block metadata from *pdf_path*.

    Parameters
    ----------
    pdf_path    : Path to the PDF file.
    part_number : Known part number (used as override if PDF extraction fails).

    Returns
    -------
    dict with keys:
        part_number, title, material_code, thickness_mm,
        mass_kg, finish, label_source
    """
    if pdfplumber is None:
        raise ImportError("pdfplumber is not installed.  Run: pip install pdfplumber==0.11.4")

    label_source = "pdf"
    result: dict = {
        "part_number": part_number,
        "title": None,
        "material_code": None,
        "thickness_mm": None,
        "mass_kg": None,
        "finish": None,
        "label_source": label_source,
    }

    try:
        with pdfplumber.open(str(pdf_path)) as pdf:
            if not pdf.pages:
                return result

            # Examine the last page (where title block usually lives for multi-sheet drawings)
            # Fall back to first page if last page is blank.
            page = pdf.pages[-1]
            words = page.extract_words()
            raw_text = page.extract_text() or ""

            if not words and len(pdf.pages) > 1:
                page = pdf.pages[0]
                words = page.extract_words()
                raw_text = page.extract_text() or ""

            # Try standard template first
            parsed = _parse_standard_template(words)

            # If key fields are missing, fall back to Jeep template
            if not parsed.get("part_number") or not parsed.get("material_code"):
                jeep = _parse_jeep_template(raw_text)
                # Merge: prefer non-None values from either attempt
                for key in parsed:
                    if parsed.get(key) is None and jeep.get(key) is not None:
                        parsed[key] = jeep[key]
                label_source = "pdf_jeep_fallback"

    except Exception as exc:
        print(f"  [pdf_parser] WARNING: could not parse {pdf_path.name}: {exc}")
        result["label_source"] = "pdf_error"
        return result

    result.update(parsed)
    result["label_source"] = label_source

    # Prefer caller-supplied part_number if the PDF extraction failed
    if not result["part_number"] and part_number:
        result["part_number"] = part_number

    return result


def borrow_from_pair(part_number: str, catalogue: dict[str, str],
                     pdf_dir: Path) -> Optional[dict]:
    """
    If *part_number*'s PDF is missing, attempt to borrow from its L/R mirror.

    Parameters
    ----------
    part_number : e.g. "3750554L"
    catalogue   : dict mapping part_number → mirror_part_number
    pdf_dir     : Directory to search for the mirror PDF

    Returns
    -------
    Parsed dict (with label_source="borrowed_pdf") or None.
    """
    mirror = catalogue.get(part_number)
    if not mirror:
        # Auto-detect L/R suffix
        if part_number.endswith("L"):
            mirror = part_number[:-1] + "R"
        elif part_number.endswith("R"):
            mirror = part_number[:-1] + "L"

    if not mirror:
        return None

    # Case-insensitive search for mirror PDF
    for f in pdf_dir.iterdir():
        if f.suffix.lower() == ".pdf" and f.stem.upper() == mirror.upper():
            result = parse_pdf(f, part_number=part_number)
            result["label_source"] = "borrowed_pdf"
            result["part_number"] = part_number   # override to actual part
            return result

    return None


# ── Standalone entry point ──────────────────────────────────────────────────

def main():
    if len(sys.argv) >= 2:
        path = Path(sys.argv[1])
        if not path.exists():
            print(f"File not found: {path}")
            sys.exit(1)
        result = parse_pdf(path)
        print(json.dumps(result, indent=2))
        return

    # Self-test: find any PDF in current directory
    pdfs = list(Path(".").glob("*.pdf")) + list(Path(".").glob("*.PDF"))
    if not pdfs:
        print("No PDF found in current directory. Provide a path as argument.")
        print("Usage: python pdf_parser.py path/to/drawing.pdf")
        sys.exit(1)

    for p in pdfs[:3]:
        print(f"\n── {p.name} ──")
        result = parse_pdf(p)
        for k, v in result.items():
            print(f"  {k:<20} {v}")


if __name__ == "__main__":
    main()
