"""Organização das saídas: pastas, previews ampliados, spritesheet, mosaico de tile, metadados."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

from PIL import Image

from .config import ROOT
from .pixelize import upscale_preview

OUTPUTS = ROOT / "outputs"


def slugify(text: str, maxlen: int = 40) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", text.lower()).strip("-")
    return s[:maxlen] or "asset"


def new_job_dir(preset: str, prompt: str, base: Path | None = None) -> Path:
    now = datetime.now()
    d = (base or OUTPUTS) / now.strftime("%Y-%m-%d") / f"{now.strftime('%H%M%S')}_{preset}_{slugify(prompt)}"
    for sub in ("raw", "nobg", "final", "preview"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    return d


def preview_factor(img: Image.Image, target_px: int = 512) -> int:
    return max(1, target_px // max(img.size))


def save_preview(img: Image.Image, path: Path, checker: bool = True) -> None:
    """Preview ampliado (nearest) sobre xadrez para enxergar a transparência."""
    big = upscale_preview(img, preview_factor(img))
    if checker and img.mode == "RGBA":
        bg = checkerboard(big.size, cell=max(8, big.width // 32))
        big = Image.alpha_composite(bg, big)
    big.save(path)


def checkerboard(size: tuple[int, int], cell: int = 16) -> Image.Image:
    w, h = size
    img = Image.new("RGBA", size, (200, 200, 200, 255))
    dark = Image.new("RGBA", (cell, cell), (160, 160, 160, 255))
    for y in range(0, h, cell):
        for x in range((y // cell % 2) * cell, w, 2 * cell):
            img.paste(dark, (x, y))
    return img


def spritesheet(images: list[Image.Image], cols: int | None = None, gap: int = 0) -> Image.Image:
    cols = cols or len(images)
    w = max(i.width for i in images)
    h = max(i.height for i in images)
    rows = (len(images) + cols - 1) // cols
    sheet = Image.new("RGBA", (cols * (w + gap) - gap, rows * (h + gap) - gap), (0, 0, 0, 0))
    for n, im in enumerate(images):
        sheet.paste(im, ((n % cols) * (w + gap), (n // cols) * (h + gap)))
    return sheet


def tile_mosaic(tile: Image.Image, n: int = 3) -> Image.Image:
    out = Image.new("RGBA", (tile.width * n, tile.height * n))
    for y in range(n):
        for x in range(n):
            out.paste(tile, (x * tile.width, y * tile.height))
    return out


def write_meta(job_dir: Path, meta: dict) -> None:
    (job_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
