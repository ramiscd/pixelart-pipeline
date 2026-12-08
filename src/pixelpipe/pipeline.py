"""Orquestração: prompt -> geração -> remoção de fundo -> pixelização -> arquivos."""

from __future__ import annotations

import time
from pathlib import Path

from PIL import Image

from .config import parse_size
from .outputs import new_job_dir, save_preview, spritesheet, tile_mosaic, write_meta
from .pixelize import PixelizeOptions, pixelize


def pixelize_options(cfg: dict) -> PixelizeOptions:
    return PixelizeOptions(
        target=parse_size(cfg.get("target")),
        palette=str(cfg.get("palette", "endesga32")),
        method=cfg.get("method", "mode"),
        dither=float(cfg.get("dither", 0.0)),
        mode="full" if cfg.get("full_frame") else "sprite",
        padding=int(cfg.get("padding", 1)),
        anchor=cfg.get("anchor", "center"),
        outline=bool(cfg.get("outline", False)),
        erode=int(cfg.get("erode", 0)),
    )


def postprocess(img: Image.Image, cfg: dict, job_dir: Path, name: str) -> tuple[Image.Image, dict]:
    """Remoção de fundo (opcional) + pixelização; salva intermediários."""
    info: dict = {}
    if cfg.get("remove_bg"):
        from .background import remove_background

        t = time.perf_counter()
        img = remove_background(img, model=cfg.get("rembg_model", "isnet-general-use"))
        info["rembg_s"] = round(time.perf_counter() - t, 2)
        img.save(job_dir / "nobg" / f"{name}.png")
    t = time.perf_counter()
    final, pinfo = pixelize(img, pixelize_options(cfg))
    info.update(pinfo)
    info["pixelize_s"] = round(time.perf_counter() - t, 2)
    final.save(job_dir / "final" / f"{name}.png")
    save_preview(final, job_dir / "preview" / f"{name}.png")
    if cfg.get("tileable"):
        save_preview(tile_mosaic(final), job_dir / "preview" / f"{name}_tile3x3.png", checker=False)
    return final, info


def run_asset(
    gen,
    cfg: dict,
    prompt: str,
    n: int = 1,
    seed: int = 42,
    style: str | None = None,
    ref: Image.Image | None = None,
    strength: float = 0.6,
    out_base: Path | None = None,
    log=print,
) -> Path:
    job_dir = new_job_dir(cfg["preset"], prompt, out_base)
    full_prompt = gen.build_prompt(cfg.get("template", "{prompt}"), prompt, style)
    log(f"  prompt: {full_prompt}")
    finals, items = [], []
    for i in range(n):
        s = seed + i
        name = f"{i:02d}_seed{s}"
        t = time.perf_counter()
        raw = gen(
            prompt=full_prompt,
            negative=cfg.get("negative"),
            width=int(cfg["width"]),
            height=int(cfg["height"]),
            steps=int(cfg["steps"]),
            guidance=float(cfg["guidance"]),
            seed=s,
            tileable=bool(cfg.get("tileable")),
            ref=ref,
            strength=strength,
        )
        gen_s = round(time.perf_counter() - t, 2)
        raw.save(job_dir / "raw" / f"{name}.png")
        final, info = postprocess(raw, cfg, job_dir, name)
        info.update(seed=s, gen_s=gen_s, file=f"final/{name}.png")
        finals.append(final)
        items.append(info)
        log(f"  [{i + 1}/{n}] seed={s} geração={gen_s}s -> {final.size[0]}x{final.size[1]}, {info['colors_used']} cores")

    if len(finals) > 1:
        sheet = spritesheet(finals, gap=0)
        sheet.save(job_dir / "final" / "sheet.png")
        save_preview(spritesheet(finals, gap=1), job_dir / "preview" / "sheet.png")

    write_meta(
        job_dir,
        {
            "prompt": prompt,
            "full_prompt": full_prompt,
            "style": style,
            "model": gen.model_key,
            "model_cfg": gen.cfg,
            "device": gen.device.name,
            "preset": cfg,
            "img2img": {"strength": strength} if ref is not None else None,
            "items": items,
        },
    )
    return job_dir
