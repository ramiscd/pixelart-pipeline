"""Remoção de fundo com rembg (onnxruntime em CPU, independe da GPU)."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from PIL import Image

DEFAULT_MODEL = "isnet-general-use"


@lru_cache(maxsize=2)
def _session(model: str):
    from rembg import new_session

    return new_session(model)


def border_color(rgb: np.ndarray, width: int = 8) -> np.ndarray:
    """Cor do fundo estimada pela mediana da moldura da imagem."""
    edges = np.concatenate(
        [rgb[:width].reshape(-1, 3), rgb[-width:].reshape(-1, 3),
         rgb[:, :width].reshape(-1, 3), rgb[:, -width:].reshape(-1, 3)]
    )
    return np.median(edges, axis=0)


def fill_holes(rgb: np.ndarray, alpha: np.ndarray, bg: np.ndarray, min_dist: float = 30.0) -> np.ndarray:
    """Preenche buracos fechados da máscara cuja cor média difere do fundo.

    O rembg às vezes remove áreas internas claras (armadura, olhos) num fundo branco.
    Um buraco que não toca a borda da imagem e não tem a cor do fundo é parte do objeto;
    um vão real (entre braço e corpo) mostra o fundo e continua transparente.
    """
    from scipy import ndimage

    opaque = alpha > 0
    holes = ndimage.binary_fill_holes(opaque) & ~opaque
    labels, n = ndimage.label(holes)
    if n == 0:
        return alpha
    out = alpha.copy()
    rgbf = rgb.astype(np.float32)
    for i in range(1, n + 1):
        region = labels == i
        mean = rgbf[region].mean(0)
        if np.linalg.norm(mean - bg) >= min_dist:
            out[region] = 255
    return out


def remove_background(img: Image.Image, model: str = DEFAULT_MODEL, threshold: int = 128,
                      fill: bool = True) -> Image.Image:
    """Retorna RGBA com alfa binário (0/255): pixel art não tem semitransparência."""
    from rembg import remove

    rgb_img = img.convert("RGB")
    out = remove(rgb_img, session=_session(model), post_process_mask=True)
    arr = np.array(out.convert("RGBA"))
    rgb = np.array(rgb_img)
    arr[..., :3] = rgb  # cores originais (o rembg pode alterar as bordas)
    alpha = np.where(arr[..., 3] >= threshold, 255, 0).astype(np.uint8)
    if fill:
        alpha = fill_holes(rgb, alpha, border_color(rgb))
    arr[..., 3] = alpha
    return Image.fromarray(arr, "RGBA")
