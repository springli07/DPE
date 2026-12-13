"""CelebA-8 with the frozen balanced partition used by the paper.

The paper partition samples 8,000 images of each class from ``split='all'``
with NumPy seed 30,000, then divides them into 60,000/4,000 samples. Official
train/test splits remain available through ``load(..., partition='official')``.
"""

import numpy as np
from torch.utils.data import Subset

from .transforms import image_transform

ATTRIBUTES = ("Male", "Mouth_Slightly_Open", "Smiling")


class EncodeAttributes:
    def __init__(self, columns):
        self.indices = tuple(columns.index(key) for key in ATTRIBUTES)

    def __call__(self, attributes):
        return sum((1 << bit) for bit, index in enumerate(self.indices)
                   if attributes[index] > 0)


def balanced_partition(labels, *, per_class=8000, train_size=60000, seed=30000):
    """Return disjoint source indices, preserving the original sampling order."""
    labels = np.asarray(labels)
    if labels.ndim != 1 or labels.size == 0:
        raise ValueError("Expected a nonempty vector of CelebA-8 labels")
    if not np.issubdtype(labels.dtype, np.integer) or np.any((labels < 0) | (labels > 7)):
        raise ValueError("CelebA-8 labels must be integers in [0, 7]")
    if not isinstance(per_class, int) or per_class <= 0:
        raise ValueError("per_class must be a positive integer")
    if not isinstance(train_size, int) or not 0 < train_size < 8 * per_class:
        raise ValueError("train_size must leave nonempty training and evaluation sets")
    rng = np.random.default_rng(seed)
    balanced = []
    for class_id in range(8):
        choices = np.flatnonzero(labels == class_id)
        if len(choices) < per_class:
            raise ValueError(f"CelebA class {class_id} has fewer than {per_class} images")
        balanced.append(rng.choice(choices, size=per_class, replace=False))
    selected = np.concatenate(balanced)
    rng.shuffle(selected)
    return selected[:train_size].astype(np.int64), selected[train_size:].astype(np.int64)


def load(root, download, *, partition="paper"):
    from torchvision.datasets import CelebA

    if partition == "paper":
        source = CelebA(
            root=root, split="all", target_type="attr",
            transform=image_transform(64), download=download,
        )
        encoder = EncodeAttributes(source.attr_names)
        source.target_transform = encoder
        # Torchvision's attribute matrix contains 0/1 values. The original
        # -1/1 encoding gives the same class labels under the positive test.
        bits = (source.attr[:, list(encoder.indices)].numpy() > 0).astype(np.int64)
        labels = bits @ np.asarray([1, 2, 4], dtype=np.int64)
        train_ids, test_ids = balanced_partition(labels)
        return Subset(source, train_ids.tolist()), Subset(source, test_ids.tolist())
    if partition != "official":
        raise ValueError("CelebA partition must be 'paper' or 'official'")
    splits = []
    for split in ("train", "test"):
        dataset = CelebA(
            root=root, split=split, target_type="attr",
            transform=image_transform(64), download=download,
        )
        dataset.target_transform = EncodeAttributes(dataset.attr_names)
        splits.append(dataset)
    return tuple(splits)
