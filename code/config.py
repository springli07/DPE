"""Configuration for local training, independent from archived paper records."""

from pathlib import Path
import math
import yaml
import torch
from datasets import DATASET_SPECS

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FILE = Path(__file__).resolve().parent / "configs" / "default.yaml"


def read_config(filename=None, overrides=None):
    with DEFAULT_FILE.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if filename:
        path = Path(filename).resolve()
        with path.open(encoding="utf-8") as stream:
            extra = yaml.safe_load(stream) or {}
        if not isinstance(extra, dict) or extra.keys() - config.keys():
            raise ValueError("Config must be a mapping with known keys")
        config.update(extra)
    for key, value in (overrides or {}).items():
        if value is not None:
            config[key] = value
    if config["dataset"] not in DATASET_SPECS:
        raise ValueError("Unknown dataset")
    for key in ("seed", "epochs", "teacher_epochs", "batch_size", "threads"):
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < (0 if key == "seed" else 1):
            raise ValueError(f"Invalid integer: {key}")
    for key in ("train_limit", "eval_limit"):
        value = config[key]
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value <= 0):
            raise ValueError(f"Invalid sample limit: {key}")
    for key in ("learning_rate", "min_learning_rate", "temperature"):
        value = float(config[key])
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"Expected positive finite {key}")
        config[key] = value
    if config["min_learning_rate"] > config["learning_rate"]:
        raise ValueError("Minimum learning rate must not exceed initial learning rate")
    for key in ("weight_decay", "alpha"):
        value = float(config[key])
        if not math.isfinite(value) or not (value >= 0 if key == "weight_decay" else 0 <= value <= 1):
            raise ValueError(f"Invalid {key}")
        config[key] = value
    if config["download"] not in (True, False):
        raise ValueError("download must be a boolean")
    if config["device"] not in ("auto", "cpu", "cuda"):
        raise ValueError("device must be auto, cpu or cuda")
    if config["device"] == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but not available")
    if config["mode"] not in ("hard", "soft", "supervised"):
        raise ValueError("mode must be hard, soft or supervised")
    for key in ("data_root", "output"):
        path = Path(config[key]).expanduser()
        config[key] = str((path if path.is_absolute() else ROOT / path).resolve())
    return config


def device_for(config):
    return ("cuda" if torch.cuda.is_available() else "cpu") if config["device"] == "auto" else config["device"]
