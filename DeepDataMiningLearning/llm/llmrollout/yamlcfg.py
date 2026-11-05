"""YAML configs -> typed dataclasses: `defaults:` inheritance, `key.sub=value` overrides, unknown key = error.

A copy of nanolm/config.py's YAML machinery (the same one llmtrain uses), so llmrollout runs on its own:
    raw  = load_yaml_with_defaults("configs/exp.yaml")       # a top-level `defaults: [base.yaml]` is merged first
    raw  = deep_merge(raw, parse_overrides(["server.gpu=6"]))
    spec = from_dict(Spec, raw)                               # rejects keys the dataclass does not have
"""
from __future__ import annotations

import copy
import dataclasses
from pathlib import Path
from typing import Any, get_type_hints

import yaml


# ------------------------------------------------------------------ YAML machinery
def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_yaml_with_defaults(path: str | Path) -> dict:
    """Load YAML; a top-level `defaults: [a.yaml, b.yaml]` is merged first (relative to file)."""
    path = Path(path)
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    merged: dict = {}
    for parent in raw.pop("defaults", []) or []:
        merged = deep_merge(merged, load_yaml_with_defaults(path.parent / parent))
    return deep_merge(merged, raw)


def set_dotted(d: dict, dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


def parse_overrides(overrides: list[str]) -> dict:
    """['model.dim=128', 'train.lr=1e-3', 'model.recur_layers=[3,4]'] -> nested dict."""
    out: dict = {}
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override must look like key.sub=value, got {item!r}")
        key, val = item.split("=", 1)
        set_dotted(out, key.strip(), yaml.safe_load(val))
    return out


def _coerce(value: Any, typ: Any, where: str) -> Any:
    if typ is float and isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if typ is float and isinstance(value, str):      # YAML reads "3e-4" as a string
        return float(value)
    if typ is int and isinstance(value, float) and value.is_integer():
        return int(value)
    if typ in (int, float, str, bool) and not isinstance(value, typ):
        raise TypeError(f"{where}: expected {typ.__name__}, got {value!r}")
    return value


def from_dict(cls, d: dict, where: str = ""):
    """Build a (nested) dataclass from a dict, rejecting unknown keys."""
    hints = get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(d) - names
    if unknown:
        raise KeyError(f"unknown config key(s) {sorted(unknown)} in section '{where or 'root'}'. "
                       f"Valid keys: {sorted(names)}")
    kwargs = {}
    for k, v in d.items():
        typ = hints[k]
        path = f"{where}.{k}" if where else k
        if dataclasses.is_dataclass(typ):
            kwargs[k] = from_dict(typ, v or {}, path)
        else:
            kwargs[k] = _coerce(v, typ, path)
    return cls(**kwargs)


def to_dict(cfg) -> dict:
    return dataclasses.asdict(cfg)


def save_config(cfg, path: str | Path) -> None:
    with open(path, "w") as f:
        yaml.safe_dump(to_dict(cfg), f, sort_keys=False)
