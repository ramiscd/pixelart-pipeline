"""Pós-processamento determinístico: imagem da IA (alta resolução) -> pixel art real.

Etapas: detectar grade (opcional), reduzir por bloco, travar paleta, limpar alfa,
encaixar no canvas alvo. Nada aqui usa IA: mesma entrada -> mesma saída.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

PALETTES_DIR = Path(__file__).resolve().parents[2] / "palettes"


# ----------------------------------------------------------------------------
# Paletas
# ----------------------------------------------------------------------------

def list_palettes() -> list[str]:
    return sorted(p.stem for p in PALETTES_DIR.glob("*.hex"))


def load_palette(name: str) -> np.ndarray:
    """Carrega paleta .hex (uma cor RRGGBB por linha) de palettes/ ou de um caminho."""
    path = Path(name)
    if not path.suffix:
        path = PALETTES_DIR / f"{name}.hex"
    if not path.exists():
        raise FileNotFoundError(
            f"Paleta '{name}' não encontrada. Disponíveis: {', '.join(list_palettes())} ou auto:N"
        )
    colors = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip().lstrip("#")
        if len(line) == 6:
            colors.append([int(line[i : i + 2], 16) for i in (0, 2, 4)])
    if not colors:
        raise ValueError(f"Paleta vazia: {path}")
    return np.array(colors, dtype=np.uint8)


def auto_palette(rgb: np.ndarray, n: int, mask: np.ndarray | None = None) -> np.ndarray:
    """Extrai n cores da própria imagem (median cut do Pillow), ignorando pixels transparentes."""
    pixels = rgb.reshape(-1, 3) if mask is None else rgb[mask]
    if len(pixels) == 0:
        return np.zeros((1, 3), dtype=np.uint8)
    strip = Image.fromarray(pixels.reshape(1, -1, 3).astype(np.uint8), "RGB")
    q = strip.quantize(colors=n, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    pal = np.array(q.getpalette()[: 3 * n], dtype=np.uint8).reshape(-1, 3)
    used = np.unique(np.array(q).ravel())
    return pal[used]


def resolve_palette(spec: str, rgb: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """'endesga32' | 'caminho/arquivo.hex' | 'auto:16'."""
    if spec.startswith("auto"):
        n = int(spec.split(":", 1)[1]) if ":" in spec else 16
        return auto_palette(rgb, n, mask)
    return load_palette(spec)


# ----------------------------------------------------------------------------
# Quantização (distância em espaço Lab, perceptualmente melhor que RGB)
# ----------------------------------------------------------------------------

def _srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    c = rgb.astype(np.float32) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m = np.array(
        [[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]],
        dtype=np.float32,
    )
    xyz = c @ m.T / np.array([0.95047, 1.0, 1.08883], dtype=np.float32)
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack(
        [116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])],
        axis=-1,
    )


_BAYER4 = (
    np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], dtype=np.float32)
    / 16.0
    - 0.5
)


def quantize_indices(rgb: np.ndarray, palette: np.ndarray, dither: float = 0.0) -> np.ndarray:
    """Retorna, para cada pixel, o índice da cor mais próxima da paleta (HxW int)."""
    h, w, _ = rgb.shape
    src = rgb.astype(np.float32)
    if dither > 0:
        ys, xs = np.mgrid[0:h, 0:w]
        src = src + (_BAYER4[ys % 4, xs % 4] * dither * 64)[..., None]
        src = np.clip(src, 0, 255)
    lab = _srgb_to_lab(src.reshape(-1, 3))
    pal_lab = _srgb_to_lab(palette)
    out = np.empty(len(lab), dtype=np.int32)
    chunk = 65536
    for i in range(0, len(lab), chunk):
        d = ((lab[i : i + chunk, None, :] - pal_lab[None, :, :]) ** 2).sum(-1)
        out[i : i + chunk] = d.argmin(1)
    return out.reshape(h, w)


# ----------------------------------------------------------------------------
# Detecção de grade
# ----------------------------------------------------------------------------

def _edge_profile(arr: np.ndarray, axis: int) -> np.ndarray:
    d = np.abs(np.diff(arr.astype(np.float32), axis=axis)).sum(-1)
    return d.mean(axis=1 - axis)


def detect_scale(img: Image.Image, min_scale: int = 2, max_scale: int = 32) -> int:
    """Estima o tamanho (em px reais) de um 'pixel' da arte.

    Em pixel art ampliada, as bordas de cor aparecem em posições múltiplas do
    tamanho do bloco. Para cada escala candidata, compara a energia de borda
    nas posições da grade (melhor offset) com a energia fora dela.
    Retorna 1 se não houver grade clara.
    """
    arr = np.array(img.convert("RGB"))
    profiles = [_edge_profile(arr, 1), _edge_profile(arr, 0)]
    best_s, best_score = 1, 1.5  # exige contraste mínimo
    for s in range(min_scale, max_scale + 1):
        score = 0.0
        for prof in profiles:
            if len(prof) < 3 * s:
                return best_s
            pos = np.arange(len(prof))
            ratios = []
            for off in range(s):
                on = (pos + 1 - off) % s == 0
                on_mean = prof[on].mean()
                off_mean = prof[~on].mean() + 1e-6
                ratios.append(on_mean / off_mean)
            score += max(ratios)
        score /= 2
        if score > best_score * 1.05:
            best_s, best_score = s, score
    return best_s


# ----------------------------------------------------------------------------
# Redução por bloco
# ----------------------------------------------------------------------------

def _to_blocks(arr: np.ndarray, out_w: int, out_h: int) -> tuple[np.ndarray, int, int]:
    """Redimensiona (nearest) para múltiplo exato do alvo e separa em blocos ky x kx."""
    h, w = arr.shape[:2]
    kx = max(1, round(w / out_w))
    ky = max(1, round(h / out_h))
    if arr.ndim == 2:
        arr = arr[..., None]
    # nearest em numpy (aceita qualquer dtype): amostra o centro de cada célula
    ys = ((np.arange(out_h * ky) + 0.5) * h / (out_h * ky)).astype(int).clip(0, h - 1)
    xs = ((np.arange(out_w * kx) + 0.5) * w / (out_w * kx)).astype(int).clip(0, w - 1)
    arr = arr[ys][:, xs]
    c = arr.shape[2]
    arr = arr.reshape(out_h, ky, out_w, kx, c).transpose(0, 2, 1, 3, 4).reshape(out_h, out_w, ky * kx, c)
    return arr, kx, ky


def block_downscale(
    rgba: np.ndarray,
    out_w: int,
    out_h: int,
    palette: np.ndarray,
    method: str = "mode",
    dither: float = 0.0,
    alpha_threshold: float = 0.5,
) -> np.ndarray:
    """Reduz RGBA (HxWx4) para out_w x out_h já travado na paleta.

    method="mode": quantiza em alta resolução e escolhe a cor mais frequente
                   de cada bloco -> bordas nítidas, sem cores "lavadas".
    method="median": mediana por canal e depois quantiza (aceita dither).
    """
    alpha = rgba[..., 3] >= 128
    if method == "mode":
        idx = quantize_indices(rgba[..., :3], palette)
        stack = np.dstack([idx.astype(np.int32), alpha.astype(np.int32)])
        blocks, _, _ = _to_blocks(stack, out_w, out_h)
        bidx, balpha = blocks[..., 0], blocks[..., 1].astype(bool)
        onehot = (bidx[..., None] == np.arange(len(palette))) & balpha[..., None]
        counts = onehot.sum(2)
        # blocos sem nenhum pixel opaco: usa contagem geral só para ter um valor
        all_counts = (bidx[..., None] == np.arange(len(palette))).sum(2)
        counts = np.where(balpha.any(2, keepdims=True), counts, all_counts)
        out_idx = counts.argmax(-1)
        out_alpha = balpha.mean(2) >= alpha_threshold
    elif method == "median":
        blocks, _, _ = _to_blocks(rgba, out_w, out_h)
        rgb = blocks[..., :3].astype(np.float32)
        a = blocks[..., 3] >= 128
        masked = np.where(a[..., None], rgb, np.nan)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # blocos 100% transparentes
            med = np.nanmedian(masked, axis=2)
        med = np.where(np.isnan(med), np.median(rgb, axis=2), med)
        out_idx = quantize_indices(med.astype(np.uint8), palette, dither=dither)
        out_alpha = a.mean(2) >= alpha_threshold
    else:
        raise ValueError(f"method inválido: {method} (use mode ou median)")
    out = np.zeros((out_h, out_w, 4), dtype=np.uint8)
    out[..., :3] = palette[out_idx]
    out[..., 3] = np.where(out_alpha, 255, 0)
    return out


# ----------------------------------------------------------------------------
# Alfa, contorno, canvas
# ----------------------------------------------------------------------------

def binarize_alpha(rgba: np.ndarray, threshold: int = 128) -> np.ndarray:
    out = rgba.copy()
    out[..., 3] = np.where(out[..., 3] >= threshold, 255, 0)
    return out


def erode_alpha(rgba: np.ndarray, px: int) -> np.ndarray:
    """Encolhe a máscara alfa em px pixels (alta resolução): remove a franja clara que
    o rembg deixa no contorno quando o fundo gerado era branco."""
    if px <= 0:
        return rgba
    from PIL import ImageFilter

    a = Image.fromarray(rgba[..., 3]).filter(ImageFilter.MinFilter(2 * px + 1))
    out = rgba.copy()
    out[..., 3] = np.array(a)
    return out


def despeckle(rgba: np.ndarray) -> np.ndarray:
    """Remove pixels opacos isolados (sem vizinho opaco em 4 direções)."""
    a = rgba[..., 3] > 0
    p = np.pad(a, 1)
    neighbors = p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
    out = rgba.copy()
    out[a & ~neighbors, 3] = 0
    return out


def add_outline(rgba: np.ndarray, color: np.ndarray) -> np.ndarray:
    """Contorno de 1px (4-vizinhança) ao redor da área opaca."""
    a = rgba[..., 3] > 0
    p = np.pad(a, 1)
    grown = p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
    ring = grown & ~a
    out = rgba.copy()
    out[ring, :3] = color
    out[ring, 3] = 255
    return out


def alpha_bbox(rgba: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(rgba[..., 3] >= 128)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def fit_size(w: int, h: int, max_w: int, max_h: int) -> tuple[int, int]:
    s = min(max_w / w, max_h / h)
    return max(1, round(w * s)), max(1, round(h * s))


def place_on_canvas(sprite: np.ndarray, cw: int, ch: int, anchor: str = "center") -> np.ndarray:
    canvas = np.zeros((ch, cw, 4), dtype=np.uint8)
    h, w = sprite.shape[:2]
    x = (cw - w) // 2
    y = (ch - h) // 2 if anchor == "center" else ch - h
    canvas[y : y + h, x : x + w] = sprite
    return canvas


# ----------------------------------------------------------------------------
# Função principal
# ----------------------------------------------------------------------------

@dataclass
class PixelizeOptions:
    target: tuple[int, int] | None = (32, 32)  # None = usar escala detectada
    palette: str = "endesga32"
    method: str = "mode"
    dither: float = 0.0
    mode: str = "sprite"  # sprite: recorta conteúdo e encaixa | full: imagem inteira (tile/cenário)
    padding: int = 1
    anchor: str = "center"  # center | bottom
    outline: bool = False
    despeckle: bool = True
    erode: int = 0  # px (na resolução de entrada) a remover da borda do alfa


def pixelize(img: Image.Image, opt: PixelizeOptions) -> tuple[Image.Image, dict]:
    """Converte imagem (RGB/RGBA, alta resolução) em pixel art no tamanho exato."""
    rgba = np.array(img.convert("RGBA"))
    info: dict = {}

    if opt.mode == "sprite":
        rgba = erode_alpha(rgba, opt.erode)
        bbox = alpha_bbox(rgba)
        if bbox is None:
            raise ValueError("Imagem totalmente transparente: nada para pixelizar.")
        x0, y0, x1, y1 = bbox
        content = rgba[y0:y1, x0:x1]
        info["bbox"] = bbox
    else:
        content = rgba

    ch, cw = content.shape[:2]
    if opt.target is None:
        s = detect_scale(img)
        info["detected_scale"] = s
        out_w, out_h = max(1, round(cw / s)), max(1, round(ch / s))
        canvas = None
    elif opt.mode == "sprite":
        tw, th = opt.target
        out_w, out_h = fit_size(cw, ch, tw - 2 * opt.padding - 2 * opt.outline, th - 2 * opt.padding - 2 * opt.outline)
        canvas = (tw, th)
    else:
        out_w, out_h = opt.target
        canvas = None

    mask = content[..., 3] >= 128
    palette = resolve_palette(opt.palette, content[..., :3], mask if mask.any() else None)
    info["palette_size"] = int(len(palette))

    small = block_downscale(content, out_w, out_h, palette, method=opt.method, dither=opt.dither)
    if opt.mode == "sprite":
        if opt.despeckle:
            small = despeckle(small)
        if opt.outline:
            darkest = palette[_srgb_to_lab(palette)[:, 0].argmin()]
            small = np.pad(small, ((1, 1), (1, 1), (0, 0)))
            small = add_outline(small, darkest)
        if canvas:
            small = place_on_canvas(small, *canvas, anchor=opt.anchor)
    else:
        small[..., 3] = 255

    small = binarize_alpha(small)
    info["size"] = [small.shape[1], small.shape[0]]
    opaque = small[..., 3] > 0
    info["colors_used"] = int(len(np.unique(small[opaque][:, :3], axis=0))) if opaque.any() else 0
    return Image.fromarray(small, "RGBA"), info


def upscale_preview(img: Image.Image, factor: int = 8) -> Image.Image:
    return img.resize((img.width * factor, img.height * factor), Image.Resampling.NEAREST)
