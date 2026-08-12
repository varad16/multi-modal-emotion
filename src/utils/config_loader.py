from __future__ import annotations

import dataclasses
from typing import Any, Dict

import yaml

from src.config import AudioConfig, Config, FusionConfig, TextConfig, TrainConfig


def _merge_dataclass(cls, overrides: Dict[str, Any]):
    base = cls()
    for key, value in overrides.items():
        if not hasattr(base, key):
            raise ValueError(f"Unknown config key '{key}' for {cls.__name__}")
        setattr(base, key, value)
    return base


def load_config(path: str) -> Config:
    """Loads a YAML config (see configs/default.yaml) and merges it over the
    dataclass defaults in src/config.py, so a YAML file only needs to
    specify the fields it wants to override.
    """
    with open(path, "r") as f:
        raw = yaml.safe_load(f) or {}

    cfg = Config()
    if "audio" in raw:
        cfg.audio = _merge_dataclass(AudioConfig, raw["audio"])
    if "text" in raw:
        cfg.text = _merge_dataclass(TextConfig, raw["text"])
    if "fusion" in raw:
        cfg.fusion = _merge_dataclass(FusionConfig, raw["fusion"])
    if "train" in raw:
        cfg.train = _merge_dataclass(TrainConfig, raw["train"])
    for key in ("data_dir", "checkpoint_dir", "log_dir"):
        if key in raw:
            setattr(cfg, key, raw[key])
    return cfg


def config_to_dict(cfg: Config) -> Dict[str, Any]:
    return dataclasses.asdict(cfg)
