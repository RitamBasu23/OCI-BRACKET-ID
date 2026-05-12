"""
stl_renderer.py — ARB Bracket Identification System
====================================================
Renders bracket STL files from multiple camera angles to generate training
images for both YOLO26 detection training and CLIP/CNN fingerprinting.

Render configuration:
    N_AZIMUTHS   = 36   (every 10°, full 360° turntable)
    N_ELEVATIONS = 3    (15°, 30°, 45°)
    Base renders = 36 × 3 = 108 per bracket
    N_AUGMENTS   = 5 augmentation variants per base render
    Total images = 108 × (1 base + 5 augments) = 648 per bracket

Background pasting (domain randomisation):
    Applied to 50% of augmented renders.
    Uses real images from data/backgrounds/ if present, otherwise generates
    synthetic backgrounds (gradient, noise, concrete, metal, solid colour).

YOLO annotation format:
    class cx cy w h  (all normalised 0-1, class always 0 = "bracket")

Usage:
    python stl_renderer.py                # render all brackets from brackets.json
    python stl_renderer.py path/to/x.stl # render a single STL
"""

import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")   # headless — no display needed
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

# ── Configuration ─────────────────────────────────────────────────────────────

N_AZIMUTHS    = 36
N_ELEVATIONS  = 3
ELEVATIONS    = [15, 30, 45]        # degrees above horizontal
RENDER_SIZE   = 640                 # pixels (square), matches YOLO training resolution
N_AUGMENTS    = 5
_HERE         = Path(__file__).parent
BG_DIR        = _HERE / "data" / "backgrounds"
RENDERS_DIR   = _HERE / "data" / "renders"
DB_PATH       = _HERE / "brackets.json"
MANIFEST_PATH = RENDERS_DIR / "render_manifest.json"
YOLO_DIR      = RENDERS_DIR / "yolo"

TRAIN_VAL_SPLIT = 0.8


# ── Background generation / pasting ──────────────────────────────────────────

class BackgroundPaster:
    """
    Pastes a white-background render onto a random background.

    If data/backgrounds/ contains images, those are used.
    Otherwise synthetic backgrounds are generated.
    """

    def __init__(self, bg_dir: Path = BG_DIR):
        self.bg_images: list[Path] = []
        if bg_dir.exists():
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
                self.bg_images.extend(bg_dir.glob(ext))
        print(f"  BackgroundPaster: {len(self.bg_images)} real background images found.")

    # ── Synthetic generators ────────────────────────────────────────────────

    @staticmethod
    def _gradient(size: int) -> Image.Image:
        arr = np.zeros((size, size, 3), dtype=np.uint8)
        c1 = np.array([random.randint(80, 200)] * 3)
        c2 = np.array([random.randint(80, 200)] * 3)
        for y in range(size):
            t = y / size
            arr[y, :] = (c1 * (1 - t) + c2 * t).astype(np.uint8)
        return Image.fromarray(arr, "RGB")

    @staticmethod
    def _noise(size: int) -> Image.Image:
        arr = np.random.randint(60, 200, (size, size, 3), dtype=np.uint8)
        img = Image.fromarray(arr, "RGB")
        return img.filter(ImageFilter.GaussianBlur(radius=1))

    @staticmethod
    def _concrete(size: int) -> Image.Image:
        base = random.randint(100, 160)
        arr = np.random.normal(base, 15, (size, size, 3)).clip(0, 255).astype(np.uint8)
        img = Image.fromarray(arr, "RGB")
        return img.filter(ImageFilter.GaussianBlur(radius=2))

    @staticmethod
    def _metal(size: int) -> Image.Image:
        arr = np.zeros((size, size, 3), dtype=np.uint8)
        stripe_val = random.randint(130, 200)
        for y in range(size):
            v = int(stripe_val + 30 * math.sin(y / 4)) % 256
            arr[y, :] = [v, v, v]
        arr = np.clip(arr + np.random.randint(-10, 10, arr.shape), 0, 255).astype(np.uint8)
        return Image.fromarray(arr, "RGB")

    @staticmethod
    def _solid(size: int) -> Image.Image:
        colour = tuple(random.randint(50, 210) for _ in range(3))
        return Image.new("RGB", (size, size), colour)

    def random_bg(self, size: int) -> Image.Image:
        if self.bg_images and random.random() < 0.6:
            try:
                img = Image.open(random.choice(self.bg_images)).convert("RGB")
                return img.resize((size, size), Image.LANCZOS)
            except Exception:
                pass
        generators = [self._gradient, self._noise, self._concrete, self._metal, self._solid]
        return random.choice(generators)(size)

    def paste(self, render: Image.Image) -> Image.Image:
        """Paste *render* (white background) onto a random background."""
        size = render.width
        bg = self.random_bg(size)
        render_arr = np.array(render.convert("RGB"))
        # Create mask: white pixels (all channels > 240) become transparent
        mask = np.all(render_arr > 240, axis=2)
        bg_arr = np.array(bg)
        composite = bg_arr.copy()
        composite[~mask] = render_arr[~mask]
        # Slight brightness jitter on the bracket region only
        jitter = random.uniform(0.85, 1.15)
        composite_f = composite.astype(float)
        composite_f[~mask] = np.clip(composite_f[~mask] * jitter, 0, 255)
        return Image.fromarray(composite_f.astype(np.uint8), "RGB")


# ── STL loading and rendering ─────────────────────────────────────────────────

def _load_stl(stl_path: Path):
    """Load STL via trimesh, return (vertices, faces) centred and normalised."""
    import trimesh
    mesh = trimesh.load(str(stl_path), force="mesh")
    verts = np.array(mesh.vertices, dtype=float)
    faces = np.array(mesh.faces, dtype=int)

    # Centre
    centroid = verts.mean(axis=0)
    verts -= centroid

    # Normalise to unit bounding box
    scale = np.abs(verts).max()
    if scale > 0:
        verts /= scale

    return verts, faces


def _rotate_vertices(verts: np.ndarray, azimuth_deg: float, elevation_deg: float) -> np.ndarray:
    """Rotate vertices by azimuth (around Z) then elevation (around X)."""
    az = math.radians(azimuth_deg)
    el = math.radians(elevation_deg)

    Rz = np.array([
        [math.cos(az), -math.sin(az), 0],
        [math.sin(az),  math.cos(az), 0],
        [0,             0,            1],
    ])
    Rx = np.array([
        [1, 0,           0          ],
        [0, math.cos(el), -math.sin(el)],
        [0, math.sin(el),  math.cos(el)],
    ])
    return (Rx @ Rz @ verts.T).T


def _render_mesh(verts: np.ndarray, faces: np.ndarray,
                 azimuth: float, elevation: float,
                 size: int = RENDER_SIZE) -> Image.Image:
    """
    Render one view of the mesh using matplotlib Poly3DCollection (headless).
    Returns a PIL Image with white background.
    """
    rv = _rotate_vertices(verts, azimuth, elevation)

    tris = rv[faces]   # (N, 3, 3)

    fig = plt.figure(figsize=(size / 100, size / 100), dpi=100)
    ax = fig.add_subplot(111, projection="3d")
    ax.set_axis_off()
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    poly = Poly3DCollection(tris, alpha=0.95, linewidths=0.1, edgecolors="#404040")
    poly.set_facecolor("#A0A8B0")
    ax.add_collection3d(poly)

    # Set equal limits
    margin = 1.2
    ax.set_xlim(-margin, margin)
    ax.set_ylim(-margin, margin)
    ax.set_zlim(-margin, margin)

    fig.tight_layout(pad=0)

    # Rasterise to PIL (buffer_rgba works across all modern matplotlib versions)
    fig.canvas.draw()
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
    w, h = fig.canvas.get_width_height()
    img = Image.frombuffer("RGBA", (w, h), buf).convert("RGB")
    plt.close(fig)

    if img.size != (size, size):
        img = img.resize((size, size), Image.LANCZOS)

    return img


def _augment(base_img: Image.Image, paster: BackgroundPaster,
             use_bg: bool) -> Image.Image:
    """Apply random photometric augmentation to a base render."""
    img = base_img.copy()

    # Brightness / contrast jitter
    img = ImageEnhance.Brightness(img).enhance(random.uniform(0.75, 1.30))
    img = ImageEnhance.Contrast(img).enhance(random.uniform(0.75, 1.30))

    # Slight Gaussian blur (simulates focus variation)
    if random.random() < 0.3:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 1.5)))

    # Background paste (domain randomisation)
    if use_bg:
        img = paster.paste(img)

    return img


# ── YOLO bounding box ─────────────────────────────────────────────────────────

def _yolo_bbox(img: Image.Image) -> Optional[tuple[float, float, float, float]]:
    """
    Find non-white pixels and return YOLO normalised bounding box (cx, cy, w, h).
    Returns None if the image appears blank.
    """
    arr = np.array(img.convert("RGB"))
    mask = ~np.all(arr > 240, axis=2)
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)

    if not rows.any():
        return None

    r_min, r_max = np.where(rows)[0][[0, -1]]
    c_min, c_max = np.where(cols)[0][[0, -1]]

    h, w = arr.shape[:2]
    cx = ((c_min + c_max) / 2) / w
    cy = ((r_min + r_max) / 2) / h
    bw = (c_max - c_min) / w
    bh = (r_max - r_min) / h

    return cx, cy, bw, bh


# ── Main rendering functions ──────────────────────────────────────────────────

def render_stl(stl_path: Path, out_dir: Path, paster: BackgroundPaster) -> list[Path]:
    """
    Render one bracket STL from all angles + augmentations.

    Returns list of saved PNG paths (base renders only, not augments).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    base_paths: list[Path] = []

    try:
        verts, faces = _load_stl(stl_path)
    except Exception as exc:
        print(f"  WARNING: could not load {stl_path.name}: {exc}")
        return []

    azimuths = [i * (360 / N_AZIMUTHS) for i in range(N_AZIMUTHS)]

    idx = 0
    for el in ELEVATIONS:
        for az in azimuths:
            base_img = _render_mesh(verts, faces, az, el)
            base_name = f"az{int(az):03d}_el{el:02d}"

            # Save base render
            base_path = out_dir / f"{base_name}_base.png"
            base_img.save(base_path)
            base_paths.append(base_path)

            # Save augmented variants
            for aug_i in range(N_AUGMENTS):
                use_bg = random.random() < 0.5
                aug_img = _augment(base_img, paster, use_bg)
                aug_path = out_dir / f"{base_name}_aug{aug_i}.png"
                aug_img.save(aug_path)

            idx += 1

    return base_paths


def render_all_brackets(db_path: Path = DB_PATH,
                        renders_dir: Path = RENDERS_DIR) -> dict:
    """
    Load brackets.json and render all brackets that have an STL.

    Returns render_manifest dict.
    """
    if not db_path.exists():
        print(f"ERROR: {db_path} not found. Run database_builder.py first.")
        sys.exit(1)

    with open(db_path) as f:
        brackets = json.load(f)

    paster = BackgroundPaster()
    manifest: dict[str, dict] = {}

    to_render = [b for b in brackets if b.get("stl_path")]
    print(f"\nRendering {len(to_render)} brackets …\n")

    for i, bracket in enumerate(to_render, 1):
        pn = bracket["part_number"]
        stl_path = Path(bracket["stl_path"])
        out_dir = renders_dir / pn

        print(f"[{i:>4}/{len(to_render)}] {pn}")

        if not stl_path.exists():
            print(f"  STL not found: {stl_path}")
            continue

        base_paths = render_stl(stl_path, out_dir, paster)
        all_pngs = list(out_dir.glob("*.png"))

        manifest[pn] = {
            "stl_path":   str(stl_path),
            "out_dir":    str(out_dir),
            "base_count": len(base_paths),
            "total_count": len(all_pngs),
        }

    renders_dir.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nManifest saved → {MANIFEST_PATH}")
    return manifest


# ── YOLO annotation generation ────────────────────────────────────────────────

def generate_yolo_annotations(db_path: Path = DB_PATH,
                               renders_dir: Path = RENDERS_DIR):
    """
    For every base render, compute YOLO bounding box and write .txt annotation.
    Uses each bracket's class_label as the YOLO class ID (multi-class identification).
    Creates train/val split and writes dataset.yaml with nc = number of brackets.
    """
    if not db_path.exists():
        print(f"ERROR: {db_path} not found.")
        sys.exit(1)

    with open(db_path) as f:
        brackets = json.load(f)

    # Build part_number → class_label mapping
    class_map: dict[str, int] = {
        b["part_number"]: b["class_label"]
        for b in brackets
        if b.get("class_label", -1) >= 0
    }
    # Build names list ordered by class_label (index = class_label)
    max_label = max(class_map.values(), default=-1)
    names: list[str] = [""] * (max_label + 1)
    for pn, lbl in class_map.items():
        names[lbl] = pn
    nc = len(names)

    yolo_dir = renders_dir / "yolo"
    (yolo_dir / "images" / "train").mkdir(parents=True, exist_ok=True)
    (yolo_dir / "images" / "val").mkdir(parents=True, exist_ok=True)
    (yolo_dir / "labels" / "train").mkdir(parents=True, exist_ok=True)
    (yolo_dir / "labels" / "val").mkdir(parents=True, exist_ok=True)

    all_images: list[Path] = []

    for bracket in brackets:
        pn = bracket["part_number"]
        part_dir = renders_dir / pn
        if not part_dir.exists():
            continue
        # Collect matplotlib base renders (PNG) and Blender renders (JPG)
        base_renders = (
            sorted(part_dir.glob("*_base.png")) +
            sorted(part_dir.glob("*.jpg")) +
            sorted(part_dir.glob("*.jpeg")) +
            sorted(part_dir.glob("*.JPG"))
        )
        all_images.extend(base_renders)

    random.shuffle(all_images)
    split_idx = int(len(all_images) * TRAIN_VAL_SPLIT)
    train_imgs = all_images[:split_idx]
    val_imgs   = all_images[split_idx:]

    annotated = 0
    skipped   = 0

    for subset, images in (("train", train_imgs), ("val", val_imgs)):
        for img_path in images:
            try:
                img = Image.open(img_path).convert("RGB")
            except Exception:
                skipped += 1
                continue

            bbox = _yolo_bbox(img)
            if bbox is None:
                skipped += 1
                continue

            # Use the bracket's class_label as the YOLO class ID
            pn     = img_path.parent.name
            cls_id = class_map.get(pn, 0)
            cx, cy, bw, bh = bbox
            label_line = f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n"

            # Symlink or copy image into yolo structure
            dst_img = yolo_dir / "images" / subset / img_path.name
            dst_lbl = yolo_dir / "labels" / subset / (img_path.stem + ".txt")

            # Copy image (use hard link if possible for speed; skip if already present)
            if not dst_img.exists():
                try:
                    os.link(img_path, dst_img)
                except (OSError, AttributeError):
                    import shutil
                    shutil.copy2(img_path, dst_img)

            dst_lbl.write_text(label_line, encoding="utf-8")
            annotated += 1

    # Write dataset.yaml with all bracket part numbers as class names
    names_str = ", ".join(f"'{n}'" for n in names)
    yaml_content = (
        f"path: {yolo_dir.resolve()}\n"
        f"train: images/train\n"
        f"val:   images/val\n"
        f"\nnc: {nc}\n"
        f"names: [{names_str}]\n"
    )
    dataset_yaml = yolo_dir / "dataset.yaml"
    dataset_yaml.write_text(yaml_content, encoding="utf-8")

    sample_names = ", ".join(names[:5]) + ("…" if nc > 5 else "")
    print(f"\n── YOLO annotation summary (32-class identification) ──")
    print(f"  Classes    : {nc}  ({sample_names})")
    print(f"  Annotated  : {annotated}")
    print(f"  Skipped    : {skipped}")
    print(f"  Train      : {len(train_imgs)}")
    print(f"  Val        : {len(val_imgs)}")
    print(f"  dataset.yaml → {dataset_yaml}")
    print(f"\n  To train YOLO26s:")
    print(f"  yolo train data={dataset_yaml} model=yolo26s.pt epochs=100 imgsz={RENDER_SIZE}")


# ── Standalone entry point ────────────────────────────────────────────────────

def main():
    if len(sys.argv) >= 2 and Path(sys.argv[1]).suffix.lower() == ".stl":
        stl_path = Path(sys.argv[1])
        out_dir  = RENDERS_DIR / stl_path.stem
        paster   = BackgroundPaster()
        print(f"Rendering single STL: {stl_path}")
        paths = render_stl(stl_path, out_dir, paster)
        print(f"Saved {len(paths)} base renders to {out_dir}")
    else:
        render_all_brackets()


if __name__ == "__main__":
    main()
