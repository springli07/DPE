"""Reject malformed or non-finite classifier outputs before interpreting labels."""

import torch


def validate_logits(logits, batch_size):
    if (not isinstance(logits, torch.Tensor) or not logits.is_floating_point()
            or logits.ndim != 2 or logits.shape[0] != batch_size or logits.shape[1] < 2):
        raise ValueError("Expected floating logits with shape (batch_size, num_classes >= 2)")
    if not torch.isfinite(logits).all():
        raise FloatingPointError("Classifier returned NaN or Inf logits")
    return logits


def checked_logits(model, inputs):
    return validate_logits(model(inputs), len(inputs))
