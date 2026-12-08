import numpy as np
import pytest
from PIL import Image

from pixelpipe.pixelize import (
    PixelizeOptions,
    add_outline,
    block_downscale,
    detect_scale,
    load_palette,
    pixelize,
    quantize_indices,
)

PAL = load_palette("pico8")


def make_sprite(size=16, seed=0) -> np.ndarray:
    """Sprite RGBA aleatório com cores da paleta, borda transparente."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(PAL), (size, size))
    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    rgba[..., :3] = PAL[idx]
    rgba[2:-2, 2:-2, 3] = 255
    return rgba


def upscale(rgba: np.ndarray, k: int, noise: int = 0, seed: int = 1) -> np.ndarray:
    big = rgba.repeat(k, 0).repeat(k, 1).astype(np.int16)
    if noise:
        rng = np.random.default_rng(seed)
        big[..., :3] += rng.integers(-noise, noise + 1, big[..., :3].shape).astype(np.int16)
    return np.clip(big, 0, 255).astype(np.uint8)


@pytest.mark.parametrize("method", ["mode", "median"])
def test_roundtrip_recovers_sprite(method):
    sprite = make_sprite(16)
    big = upscale(sprite, 8, noise=6)
    out = block_downscale(big, 16, 16, PAL, method=method)
    opaque = sprite[..., 3] > 0
    assert np.array_equal(out[..., 3] > 0, opaque)
    assert np.array_equal(out[opaque][:, :3], sprite[opaque][:, :3])


def test_detect_scale():
    sprite = make_sprite(32, seed=3)
    sprite[..., 3] = 255
    for k in (4, 8, 12):
        img = Image.fromarray(upscale(sprite, k, noise=4), "RGBA")
        assert detect_scale(img) == k


def test_detect_scale_no_grid():
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
    assert detect_scale(Image.fromarray(noise)) == 1


def test_only_palette_colors_and_binary_alpha():
    rng = np.random.default_rng(5)
    img = rng.integers(0, 256, (200, 200, 4), dtype=np.uint8)
    out, info = pixelize(Image.fromarray(img, "RGBA"), PixelizeOptions(target=(24, 24), palette="pico8"))
    arr = np.array(out)
    assert out.size == (24, 24)
    assert set(np.unique(arr[..., 3])) <= {0, 255}
    pal_set = {tuple(c) for c in PAL}
    opaque = arr[arr[..., 3] > 0][:, :3]
    assert {tuple(c) for c in opaque} <= pal_set


@pytest.mark.parametrize("target", [(16, 16), (32, 32), (48, 64)])
def test_sprite_exact_size_and_anchor(target):
    sprite = make_sprite(16)
    big = Image.fromarray(upscale(sprite, 10), "RGBA")
    out, _ = pixelize(big, PixelizeOptions(target=target, palette="pico8", anchor="bottom", padding=1))
    arr = np.array(out)
    assert out.size == target
    # ancorado embaixo: última linha (antes do padding) tem pixels opacos
    assert arr[-1, :, 3].max() == 255 or arr[-2, :, 3].max() == 255


def test_full_mode_opaque():
    rng = np.random.default_rng(2)
    img = Image.fromarray(rng.integers(0, 256, (432, 768, 3), dtype=np.uint8))
    out, _ = pixelize(img, PixelizeOptions(target=(192, 108), palette="auto:16", mode="full"))
    arr = np.array(out)
    assert out.size == (192, 108)
    assert arr[..., 3].min() == 255
    assert len(np.unique(arr[..., :3].reshape(-1, 3), axis=0)) <= 16


def test_auto_target_uses_detected_scale():
    sprite = make_sprite(20)
    big = Image.fromarray(upscale(sprite, 6, noise=3), "RGBA")
    out, info = pixelize(big, PixelizeOptions(target=None, palette="pico8", despeckle=False))
    # bbox do conteúdo = 16x16 pixels de arte (borda de 2 transparente)
    assert out.size == (16, 16)


def test_outline():
    rgba = np.zeros((5, 5, 4), dtype=np.uint8)
    rgba[2, 2] = [255, 0, 0, 255]
    out = add_outline(rgba, np.array([0, 0, 0], dtype=np.uint8))
    assert (out[..., 3] > 0).sum() == 5


def test_quantize_exact_palette_colors():
    img = PAL[None, :, :]
    idx = quantize_indices(img, PAL)
    assert list(idx[0]) == list(range(len(PAL)))


def test_erode_alpha_shrinks_mask():
    from pixelpipe.pixelize import erode_alpha

    rgba = np.zeros((20, 20, 4), dtype=np.uint8)
    rgba[5:15, 5:15, 3] = 255
    out = erode_alpha(rgba, 2)
    assert (out[..., 3] > 0).sum() == 6 * 6


def test_fill_holes_keeps_background_colored_gaps():
    from pixelpipe.background import fill_holes

    rgb = np.full((40, 40, 3), 250, dtype=np.uint8)  # fundo branco
    rgb[5:35, 5:35] = [40, 40, 60]                   # objeto escuro
    rgb[10:15, 10:15] = [190, 195, 210]              # área interna clara (armadura)
    rgb[25:30, 25:30] = 250                          # vão real mostrando o fundo
    alpha = np.zeros((40, 40), dtype=np.uint8)
    alpha[5:35, 5:35] = 255
    alpha[10:15, 10:15] = 0  # rembg removeu por engano
    alpha[25:30, 25:30] = 0  # vão real
    out = fill_holes(rgb, alpha, np.array([250, 250, 250]))
    assert out[12, 12] == 255
    assert out[27, 27] == 0
