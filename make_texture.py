"""
make_texture.py — ARB Bracket Identification System
====================================================
Generates synthetic desk textures for Blender backgrounds.

Output:
    data/backgrounds/arb_desk_synthetic.jpg
    data/backgrounds/arb_desk_dark.jpg

Usage:
    python make_texture.py
"""

from pathlib import Path

import numpy as np
from PIL import Image

_HERE   = Path(__file__).parent
OUT_DIR = _HERE / 'data' / 'backgrounds'


def make_texture(base_color: list, sigma: float, output_path: Path):
    base  = np.array(base_color, dtype=np.float32)
    noise = np.random.normal(0, sigma, (1024, 1024, 3)).astype(np.float32)
    img   = np.clip(base + noise, 0, 255).astype(np.uint8)
    Image.fromarray(img).save(str(output_path), quality=95)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    make_texture([190, 192, 195], sigma=8, output_path=OUT_DIR / 'arb_desk_synthetic.jpg')
    make_texture([160, 162, 165], sigma=8, output_path=OUT_DIR / 'arb_desk_dark.jpg')

    print(f"Saved 2 desk textures to {OUT_DIR}")


if __name__ == '__main__':
    main()
