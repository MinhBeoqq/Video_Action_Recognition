from __future__ import annotations

import json
import os
import random
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import numpy as np

try:
    import yaml
except ImportError:  # pragma: no cover - handled at runtime if missing
    yaml = None

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "train.yaml"

DEFAULT_CONFIG: Dict[str, Any] = {
    "seed": 42,
    "paths": {
        "dataset_dir": "dataset",
        "frames_dir": "frames",
        "checkpoints_dir": "checkpoints",
        "final_model_path": "action_model.h5",
        "training_results_path": "training_results.png",
        "training_log_path": "checkpoints/training.log",
    },
    "data": {
        "classes": ["basketball", "archery", "benchpress"],
        "img_size": 112,
        "max_frames": 15,
        "validation_split": 0.2,
        "shuffle_seed": 42,
        "augment_flip_probability": 0.5,
    },
    "model": {
        "base_model": "MobileNet",
        "trainable_backbone_layers": 10,
        "lstm_units": 64,
        "dense_units": 64,
        "dropout": 0.5,
        "learning_rate": 1e-4,
    },
    "training": {
        "epochs": 10,
        "batch_size": 4,
        "early_stopping_patience": 3,
        "reduce_lr_patience": 2,
        "reduce_lr_factor": 0.5,
        "resume": True,
    },
    "prediction": {
        "confidence_threshold": 0.70,
        "margin_threshold": 0.20,
    },
}


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(merged.get(key), dict) and isinstance(value, dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def load_yaml_config(config_path: Optional[str | Path] = None) -> Dict[str, Any]:
    if yaml is None:
        return {}

    path = Path(config_path) if config_path else CONFIG_PATH
    if not path.exists():
        return {}

    with path.open("r", encoding="utf-8") as file:
        loaded = yaml.safe_load(file) or {}

    if not isinstance(loaded, dict):
        raise ValueError(f"Configuration file must contain a mapping: {path}")

    return loaded


def load_project_config(config_path: Optional[str | Path] = None) -> Dict[str, Any]:
    return deep_merge(DEFAULT_CONFIG, load_yaml_config(config_path))


def project_path(*parts: str | Path) -> Path:
    return PROJECT_ROOT.joinpath(*parts)


def ensure_directory(path: str | Path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def resolve_project_path(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def first_existing_path(paths: Iterable[str | Path]) -> Optional[Path]:
    for candidate in paths:
        candidate_path = Path(candidate)
        if candidate_path.exists():
            return candidate_path
    return None


def save_json(path: str | Path, data: Any) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def load_json(path: str | Path, default: Any = None) -> Any:
    json_path = Path(path)
    if not json_path.exists():
        return default

    try:
        with json_path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except json.JSONDecodeError:
        return default


def set_global_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import tensorflow as tf
    except Exception:
        return

    tf.random.set_seed(seed)


def find_case_insensitive_child(parent_dir: str | Path, target_name: str) -> Optional[Path]:
    parent_path = Path(parent_dir)
    if not parent_path.exists():
        return None

    for child in parent_path.iterdir():
        if child.is_dir() and child.name.lower() == target_name.lower():
            return child

    fallback = parent_path / target_name
    return fallback if fallback.exists() else None


def to_serializable_config(config: Dict[str, Any]) -> Dict[str, Any]:
    def convert(value: Any) -> Any:
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, dict):
            return {key: convert(item) for key, item in value.items()}
        if isinstance(value, list):
            return [convert(item) for item in value]
        return value

    return convert(config)
