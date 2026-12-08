"""Seleção de dispositivo: cuda (NVIDIA) > xpu (Intel GPU) > cpu.

Override: variável de ambiente PIXELPIPE_DEVICE=cpu|xpu|cuda ou opção --device.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

import torch


@dataclass
class DeviceInfo:
    name: str  # cuda | xpu | cpu
    dtype: torch.dtype
    label: str


def _xpu_ok() -> bool:
    try:
        if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
            return False
        a = torch.randn(64, 64, device="xpu", dtype=torch.float16)
        _ = (a @ a).sum().item()
        return True
    except Exception:
        return False


def pick_device(requested: str | None = None) -> DeviceInfo:
    req = (requested or os.environ.get("PIXELPIPE_DEVICE") or "auto").lower()

    if req in ("auto", "cuda") and torch.cuda.is_available():
        return DeviceInfo("cuda", torch.float16, torch.cuda.get_device_name(0))
    if req in ("auto", "xpu") and _xpu_ok():
        return DeviceInfo("xpu", torch.float16, torch.xpu.get_device_name(0))
    if req not in ("auto", "cpu"):
        print(f"[aviso] dispositivo '{req}' indisponível, usando CPU")
    torch.set_num_threads(os.cpu_count() or 4)
    return DeviceInfo("cpu", torch.float32, "CPU")


def benchmark(dev: DeviceInfo, n: int = 1024, iters: int = 10) -> float:
    """GFLOPS aproximados de matmul, só para comparar dispositivos."""
    a = torch.randn(n, n, device=dev.name, dtype=dev.dtype)
    b = torch.randn(n, n, device=dev.name, dtype=dev.dtype)
    (a @ b).sum().item()
    t = time.perf_counter()
    for _ in range(iters):
        c = a @ b
    c.sum().item()
    dt = time.perf_counter() - t
    return 2 * n**3 * iters / dt / 1e9
