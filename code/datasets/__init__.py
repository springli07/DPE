"""Dataset factories. Each sample is a CHW tensor and an integer class."""

from pathlib import Path

from . import celeba, cifar10, fashion_mnist

# (num_classes, in_channels, image_size)
DATASET_SPECS = {
    "fashion_mnist": (10, 1, 28),
    "cifar10": (10, 3, 32),
    "celeba8": (8, 3, 64),
}
_LOADERS = {"fashion_mnist": fashion_mnist, "cifar10": cifar10, "celeba8": celeba}


def load_datasets(name, root, download=False):
    """Return training/evaluation datasets; CelebA uses the paper partition.

    Downloads require explicit opt-in. ``celeba.load(..., partition='official')``
    is available for generic CelebA experiments, outside the paper protocol.
    """
    if name not in _LOADERS:
        raise ValueError(f"Unknown dataset {name!r}. Choose from {', '.join(DATASET_SPECS)}")
    return _LOADERS[name].load(Path(root).expanduser(), download)
