"""Image conversion (webp/jpg/tif -> PNG), hashing, LLM copies."""

from __future__ import annotations

import base64
import hashlib
import io
from pathlib import Path

import imagehash
from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = 200_000_000


def to_png(src: Path, dest: Path) -> dict:
    """Convert any Pillow-readable image to PNG (grayscale kept as L). Returns image info."""
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im)
        if getattr(im, "n_frames", 1) > 1:
            im.seek(0)
        if im.mode in ("L", "RGB"):
            out = im.copy()
        elif im.mode in ("I;16", "I;16B", "I", "F"):
            out = ImageOps.autocontrast(im.convert("F").convert("L"))
        elif im.mode in ("LA", "PA") or (im.mode == "P" and "transparency" in im.info) or im.mode == "RGBA":
            rgba = im.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            out = Image.alpha_composite(bg, rgba).convert("RGB")
        else:
            out = im.convert("RGB")
    if out.mode == "RGB" and _is_gray(out):
        out = out.convert("L")
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.save(dest, format="PNG", optimize=True)
    data = dest.read_bytes()
    return {
        "path": str(dest),
        "sha256": hashlib.sha256(data).hexdigest(),
        "phash": str(imagehash.phash(out)),
        "w": out.width,
        "h": out.height,
        "mode": out.mode,
        "source_format": src.suffix.lower().lstrip("."),
    }


def _is_gray(im: Image.Image, tol: int = 6) -> bool:
    small = im.resize((64, 64))
    for r, g, b in small.getdata():
        if abs(r - g) > tol or abs(g - b) > tol:
            return False
    return True


def llm_data_url(path: Path, max_side: int) -> str:
    """Downscaled PNG as a data URL (llama.cpp's image loader reads PNG/JPEG, not WebP)."""
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def phash_distance(a: str, b: str) -> int:
    return imagehash.hex_to_hash(a) - imagehash.hex_to_hash(b)
