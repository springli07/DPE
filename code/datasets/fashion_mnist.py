"""Read raw or gzipped Fashion-MNIST IDX pairs without extracting extra files."""

import gzip
from pathlib import Path
import struct

import torch
from torch.utils.data import Dataset


def _read_idx(folder, name, image):
    path = folder / name
    if not path.is_file():
        path = folder / (name + ".gz")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as stream:
        header = stream.read(16 if image else 8)
        if len(header) != (16 if image else 8):
            raise ValueError(f"Truncated IDX header in {path}")
        magic, count = struct.unpack(">II", header[:8])
        if magic != (2051 if image else 2049) or count == 0:
            raise ValueError(f"Invalid IDX header in {path}")
        if image and struct.unpack(">II", header[8:]) != (28, 28):
            raise ValueError(f"Expected 28 by 28 images in {path}")
        payload = bytearray(stream.read())
    if len(payload) != count * (784 if image else 1):
        raise ValueError(f"Unexpected IDX payload length in {path}")
    return torch.frombuffer(payload, dtype=torch.uint8)


class FashionMNIST(Dataset):
    def __init__(self, folder, split):
        self.data = _read_idx(folder, split + "-images-idx3-ubyte", True).view(-1, 1, 28, 28)
        self.targets = _read_idx(folder, split + "-labels-idx1-ubyte", False).long()
        if len(self.data) != len(self.targets) or self.targets.max().item() > 9:
            raise ValueError(f"Invalid {split} image/label pairs in {folder}")

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        return self.data[index].float().div_(255), int(self.targets[index])


def load(root, download):
    root = Path(root).expanduser()
    for folder in (root / "FashionMNIST" / "raw", root / "raw", root):
        if any((folder / ("train-images-idx3-ubyte" + suffix)).is_file()
               for suffix in ("", ".gz")):
            try:
                return FashionMNIST(folder, "train"), FashionMNIST(folder, "t10k")
            except FileNotFoundError:
                if not download:
                    raise
    if not download:
        raise FileNotFoundError(
            f"Missing Fashion-MNIST IDX files under {root}. "
            "Set download=True or supply the train and t10k pairs."
        )

    from torchvision.datasets import FashionMNIST as TorchvisionFashionMNIST
    from .transforms import image_transform

    return tuple(
        TorchvisionFashionMNIST(root=root, train=train, transform=image_transform(), download=True)
        for train in (True, False)
    )
