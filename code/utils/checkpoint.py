"""Save architecture metadata with weights; load tensors without pickle objects."""

from pathlib import Path
import torch
from networks import build_model


def save_checkpoint(path, model, model_spec, metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    weights = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    torch.save({"format_version": 1, "model": dict(model_spec),
                "state_dict": weights, "metadata": metadata}, path)


def load_checkpoint(path, device="cpu"):
    record = torch.load(path, map_location="cpu", weights_only=True)
    if record.get("format_version") != 1:
        raise ValueError("Unsupported checkpoint format")
    for name, value in record["state_dict"].items():
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"Checkpoint value is not a tensor: {name}")
        if not torch.isfinite(value).all():
            raise FloatingPointError(f"Checkpoint contains NaN or Inf: {name}")
    model = build_model(**record["model"])
    model.load_state_dict(record["state_dict"], strict=True)
    model.to(device).eval()
    return model, record
