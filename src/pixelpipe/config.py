"""Leitura de config/presets.yaml e config/models.yaml."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "config"


def _load(name: str) -> dict:
    return yaml.safe_load((CONFIG_DIR / name).read_text(encoding="utf-8"))


def load_presets() -> dict:
    return _load("presets.yaml")


def load_models() -> dict:
    return _load("models.yaml")


def get_preset(name: str, overrides: dict | None = None) -> dict:
    """Preset = defaults + preset + overrides (valores None são ignorados)."""
    data = load_presets()
    if name not in data["presets"]:
        raise KeyError(f"Preset '{name}' não existe. Opções: {', '.join(data['presets'])}")
    cfg = deepcopy(data.get("defaults", {}))
    cfg.update(data["presets"][name])
    cfg["preset"] = name
    for k, v in (overrides or {}).items():
        if v is not None:
            cfg[k] = v
    return cfg


def get_model(key: str | None) -> tuple[str, dict]:
    data = load_models()
    key = key or data["default"]
    if key not in data["models"]:
        raise KeyError(f"Modelo '{key}' não existe. Opções: {', '.join(data['models'])}")
    return key, data["models"][key]


def parse_size(s: str | list | tuple | None) -> tuple[int, int] | None:
    if s is None or s == "auto":
        return None
    if isinstance(s, (list, tuple)):
        return int(s[0]), int(s[1])
    s = str(s).lower()
    if "x" in s:
        w, h = s.split("x")
        return int(w), int(h)
    return int(s), int(s)
