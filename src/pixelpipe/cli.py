"""CLI: pixelpipe info | gen | post | batch."""

from __future__ import annotations

import os
import time

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")  # silencia avisos irrelevantes (torchvision)
from pathlib import Path
from typing import Optional

import typer
import yaml
from PIL import Image

app = typer.Typer(add_completion=False, help="Pipeline local de assets pixel art.")


@app.command()
def info(bench: bool = typer.Option(True, help="Mede GFLOPS de matmul em cada dispositivo")):
    """Mostra dispositivos, versões, presets, modelos e paletas."""
    import diffusers
    import torch

    from .config import load_models, load_presets
    from .device import DeviceInfo, benchmark, pick_device
    from .pixelize import list_palettes

    typer.echo(f"torch {torch.__version__} | diffusers {diffusers.__version__}")
    typer.echo(f"cuda disponível: {torch.cuda.is_available()}")
    xpu = hasattr(torch, "xpu") and torch.xpu.is_available()
    typer.echo(f"xpu disponível: {xpu}" + (f" ({torch.xpu.get_device_name(0)})" if xpu else ""))
    dev = pick_device()
    typer.echo(f"dispositivo escolhido: {dev.name} ({dev.label}, {dev.dtype})")
    if bench:
        devs = {dev.name: dev}
        devs.setdefault("cpu", DeviceInfo("cpu", torch.float32, "CPU"))
        for d in devs.values():
            typer.echo(f"  matmul {d.name}/{str(d.dtype).split('.')[-1]}: {benchmark(d):.0f} GFLOPS")
    typer.echo(f"presets: {', '.join(load_presets()['presets'])}")
    m = load_models()
    typer.echo(f"modelos: {', '.join(m['models'])} (padrão: {m['default']})")
    typer.echo(f"paletas: {', '.join(list_palettes())} (ou auto:N)")


def _load_generator(model: Optional[str], device: Optional[str]):
    from .config import get_model
    from .device import pick_device
    from .generate import Generator

    dev = pick_device(device)
    key, mcfg = get_model(model)
    typer.echo(f"Carregando modelo '{key}' em {dev.name} ({dev.label})...")
    gen = Generator(key, mcfg, dev)
    typer.echo(f"  pronto em {gen.load_seconds:.1f}s")
    return gen


@app.command()
def gen(
    prompt: str = typer.Option(..., "--prompt", "-p", help="O que gerar, ex.: 'knight with sword'"),
    preset: str = typer.Option("sprite", help="sprite | item | tile | background"),
    n: int = typer.Option(1, "-n", help="Quantidade de variações (seeds consecutivas)"),
    seed: Optional[int] = typer.Option(None, help="Seed inicial"),
    style: Optional[str] = typer.Option(None, help="Texto de estilo comum (consistência entre assets)"),
    size: Optional[str] = typer.Option(None, help="Tamanho final, ex.: 32, 48x64"),
    palette: Optional[str] = typer.Option(None, help="Paleta: pico8, sweetie16, endesga32, auto:16, arquivo.hex"),
    steps: Optional[int] = typer.Option(None, help="Passos de difusão"),
    guidance: Optional[float] = typer.Option(None, help="CFG (com LCM: 1.0 a 2.0)"),
    model: Optional[str] = typer.Option(None, help="Chave em config/models.yaml"),
    outline: Optional[bool] = typer.Option(None, help="Contorno de 1px"),
    ref: Optional[Path] = typer.Option(None, help="Imagem de referência (img2img) para manter consistência"),
    strength: float = typer.Option(0.6, help="img2img: 0 = igual à referência, 1 = ignora"),
    device: Optional[str] = typer.Option(None, help="cuda | xpu | cpu (padrão: automático)"),
    out: Optional[Path] = typer.Option(None, help="Pasta base de saída (padrão: outputs/)"),
):
    """Gera asset(s) a partir de um prompt."""
    from .config import get_preset
    from .pipeline import run_asset

    cfg = get_preset(
        preset,
        {"target": size, "palette": palette, "steps": steps, "guidance": guidance, "outline": outline},
    )
    g = _load_generator(model, device)
    ref_img = Image.open(ref) if ref else None
    t = time.perf_counter()
    job = run_asset(g, cfg, prompt, n=n, seed=seed if seed is not None else cfg["seed"],
                    style=style, ref=ref_img, strength=strength, out_base=out, log=typer.echo)
    typer.echo(f"Concluído em {time.perf_counter() - t:.1f}s -> {job}")


@app.command()
def post(
    images: list[Path] = typer.Argument(..., help="Imagem(ns) de entrada"),
    size: str = typer.Option("32", help="Tamanho final (32, 48x64) ou 'auto' (detecta a grade)"),
    palette: str = typer.Option("endesga32", help="Paleta ou auto:N"),
    method: str = typer.Option("mode", help="mode (nítido) | median (aceita dither)"),
    dither: float = typer.Option(0.0, help="Intensidade do dither ordenado (só method=median)"),
    remove_bg: bool = typer.Option(False, "--remove-bg", help="Remover fundo com rembg"),
    full: bool = typer.Option(False, "--full", help="Imagem inteira (tile/cenário) em vez de recortar o objeto"),
    anchor: str = typer.Option("center", help="center | bottom"),
    outline: bool = typer.Option(False, "--outline", help="Contorno de 1px"),
    tileable: bool = typer.Option(False, "--tileable", help="Gera mosaico 3x3 de verificação"),
    erode: int = typer.Option(4, help="Px a remover da borda do alfa (tira a franja do fundo)"),
    out: Optional[Path] = typer.Option(None, help="Pasta base de saída"),
):
    """Só pós-processamento: transforma imagens existentes em pixel art."""
    from .outputs import new_job_dir, write_meta
    from .pipeline import postprocess

    cfg = {"preset": "post", "target": size, "palette": palette, "method": method, "dither": dither,
           "remove_bg": remove_bg, "full_frame": full, "anchor": anchor, "outline": outline,
           "tileable": tileable, "erode": erode}
    job = new_job_dir("post", images[0].stem, out)
    items = []
    for i, p in enumerate(images):
        img = Image.open(p)
        img.save(job / "raw" / f"{i:02d}_{p.stem}.png")
        final, inf = postprocess(img, cfg, job, f"{i:02d}_{p.stem}")
        inf["source"] = str(p)
        items.append(inf)
        typer.echo(f"{p.name} -> {final.size[0]}x{final.size[1]}, {inf['colors_used']} cores"
                   + (f", escala detectada {inf['detected_scale']}" if "detected_scale" in inf else ""))
    write_meta(job, {"preset": cfg, "items": items})
    typer.echo(f"-> {job}")


@app.command()
def batch(
    jobfile: Path = typer.Argument(..., help="YAML com a lista de assets (ver jobs/example.yaml)"),
    device: Optional[str] = typer.Option(None, help="cuda | xpu | cpu"),
    out: Optional[Path] = typer.Option(None, help="Pasta base de saída"),
):
    """Gera vários assets carregando o modelo uma vez só."""
    from .config import get_preset
    from .pipeline import run_asset

    job = yaml.safe_load(jobfile.read_text(encoding="utf-8"))
    g = _load_generator(job.get("model"), device)
    shared = {k: job.get(k) for k in ("palette", "steps", "guidance", "outline")}
    base_seed = int(job.get("seed", 42))
    t0 = time.perf_counter()
    for i, a in enumerate(job["assets"]):
        over = dict(shared)
        over.update({k: a.get(k) for k in ("palette", "steps", "guidance", "outline")})
        over["target"] = a.get("size")
        cfg = get_preset(a.get("preset", "sprite"), over)
        typer.echo(f"[{i + 1}/{len(job['assets'])}] {cfg['preset']}: {a['prompt']}")
        ref = Image.open(a["ref"]) if a.get("ref") else None
        d = run_asset(g, cfg, a["prompt"], n=int(a.get("n", 1)), seed=int(a.get("seed", base_seed)),
                      style=a.get("style", job.get("style")), ref=ref,
                      strength=float(a.get("strength", 0.6)), out_base=out, log=typer.echo)
        typer.echo(f"  -> {d}")
    typer.echo(f"Lote concluído em {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    app()
