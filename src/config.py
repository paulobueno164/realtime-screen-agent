"""Carrega configuração a partir de YAML."""
from __future__ import annotations

import os
from pathlib import Path

import yaml


def load_config(path: str | Path | None = None) -> dict:
    if path is None:
        base = Path(__file__).resolve().parent.parent
        path = base / "config" / "default.yaml"
    path = Path(path)
    if not path.exists():
        return _default_config()
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or _default_config()


def _default_config() -> dict:
    return {
        "capture": {"fps": 12, "width": 1280, "height": 720, "ring_buffer_seconds": 2, "monitor": 0},
        "pipeline": {
            "sample_fps": 3,
            "embed_device": "cuda",
            "change_detection": {
                "threshold": 0.999,
                "use_pixel_diff": True,
                "pixel_scale": 64,
                "pixel_threshold": 1.5,
                "pixel_scales": [32, 128],
                "region_grid": 4,
            },
        },
        "embedding": {"model_id": "google/siglip-base-patch16-224", "image_size": 224},
        "state": {
            "aggregator": {
                "window_seconds": 5.0,
                "min_embeddings": 2,
                "max_embeddings": None,
                "weight_by_recency": "exponential",
                "decay_half_life_seconds": 1.0,
            },
            "classifier": {"k": 3, "examples_path": "data/state_examples", "dedup_min_similarity": 0.98},
            "state_ids": ["unknown", "desktop", "browser", "menu"],
            "unknown_threshold": 0.5,
            "margin_threshold": None,
            "classify_only_on_change": False,
            "hysteresis": {"min_consecutive_predictions": 3, "min_seconds_in_state": 0.5},
        },
        "phase3": {
            "executor": {"dry_run": True},
            "transitions": [],
        },
    }
