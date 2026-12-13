"""Dataset checks use generated IDX records and mocked CelebA metadata."""

import gzip
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from datasets import load_datasets
from datasets.celeba import EncodeAttributes, balanced_partition, load as load_celeba


def write_idx(root, *, compressed=False, labels=(0, 9)):
    for split in ("train", "t10k"):
        n = len(labels)
        image_bytes = bytes(range(256)) * ((n * 784 + 255) // 256)
        pairs = {
            split + "-images-idx3-ubyte": struct.pack(">IIII", 2051, n, 28, 28) + image_bytes[:n * 784],
            split + "-labels-idx1-ubyte": struct.pack(">II", 2049, n) + bytes(labels),
        }
        for name, payload in pairs.items():
            target = root / (name + (".gz" if compressed else ""))
            target.write_bytes(gzip.compress(payload) if compressed else payload)


class DatasetTests(unittest.TestCase):
    def test_raw_and_gzip_idx_paths(self):
        for compressed in (False, True):
            for folder_name in ("", "raw", "FashionMNIST/raw"):
                with self.subTest(compressed=compressed, folder=folder_name), tempfile.TemporaryDirectory() as td:
                    root = Path(td)
                    raw = root / folder_name
                    raw.mkdir(parents=True, exist_ok=True)
                    write_idx(raw, compressed=compressed)
                    train, test = load_datasets("fashion_mnist", root)
                    self.assertEqual((len(train), len(test)), (2, 2))
                    image, label = train[1]
                    self.assertEqual(image.shape, (1, 28, 28))
                    self.assertEqual(image.dtype, torch.float32)
                    self.assertEqual(label, 9)
                    self.assertEqual(float(image.min()), 0.0)
                    self.assertEqual(float(image.max()), 1.0)
                    self.assertTrue(torch.equal(image, test[1][0]))

    def test_invalid_idx_header_payload_and_label(self):
        for payload in (b"bad", struct.pack(">IIII", 2050, 2, 28, 28),
                        struct.pack(">IIII", 2051, 2, 27, 28),
                        struct.pack(">IIII", 2051, 2, 28, 28) + b"short"):
            with self.subTest(payload=payload[:16]), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                write_idx(root)
                (root / "train-images-idx3-ubyte").write_bytes(payload)
                with self.assertRaises(ValueError):
                    load_datasets("fashion_mnist", root)
        with tempfile.TemporaryDirectory() as td:
            write_idx(Path(td), labels=(0, 10))
            with self.assertRaises(ValueError):
                load_datasets("fashion_mnist", td)

    def test_missing_data_does_not_download(self):
        with tempfile.TemporaryDirectory() as td, patch("urllib.request.urlopen") as download:
            with self.assertRaises(FileNotFoundError):
                load_datasets("fashion_mnist", td)
            download.assert_not_called()
        with self.assertRaises(ValueError):
            load_datasets("unknown", ".")

    def test_celeba_encoding(self):
        columns = ["Smiling", "Other", "Male", "Mouth_Slightly_Open"]
        encode = EncodeAttributes(columns)
        for label in range(8):
            row = torch.tensor([int(bool(label & 4)), 0, int(bool(label & 1)), int(bool(label & 2))])
            self.assertEqual(encode(row), label)
            self.assertEqual(encode(2 * row - 1), label)

    def test_balanced_partition_matches_original_algorithm(self):
        labels = np.tile(np.arange(8), 8001)
        train, test = balanced_partition(labels)
        self.assertEqual((len(train), len(test)), (60000, 4000))
        self.assertEqual(len(np.unique(np.concatenate([train, test]))), 64000)
        self.assertEqual(np.bincount(labels[np.r_[train, test]]).tolist(), [8000] * 8)
        rng = np.random.default_rng(30000)
        expected = np.concatenate([rng.choice(np.flatnonzero(labels == k), size=8000, replace=False)
                                   for k in range(8)])
        rng.shuffle(expected)
        np.testing.assert_array_equal(train, expected[:60000])
        np.testing.assert_array_equal(test, expected[60000:])

    def test_balanced_partition_rejects_invalid_metadata(self):
        with self.assertRaisesRegex(ValueError, "fewer than"):
            balanced_partition(np.arange(8))
        for labels in ([], [[0, 1]], [0.0, 1.0], [0, 8]):
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                balanced_partition(labels)
        with self.assertRaises(ValueError):
            balanced_partition(np.arange(8), per_class=0)
        with self.assertRaises(ValueError):
            balanced_partition(np.arange(8), per_class=1, train_size=8)

    def test_celeba_default_uses_all_images(self):
        class FakeCelebA:
            attr_names = ["Male", "Mouth_Slightly_Open", "Smiling"]

            def __init__(self, **kwargs):
                self.split = kwargs["split"]
                labels = torch.arange(64000) % 8
                self.attr = torch.stack([(labels >> bit) & 1 for bit in range(3)], dim=1)
                self.target_transform = None

            def __len__(self):
                return len(self.attr)

            def __getitem__(self, index):
                return torch.zeros(3, 64, 64), self.target_transform(self.attr[index])

        with patch("torchvision.datasets.CelebA", FakeCelebA):
            train, test = load_celeba(Path("unused"), False)
            self.assertEqual((len(train), len(test)), (60000, 4000))
            self.assertEqual(train.dataset.split, "all")
            self.assertTrue(set(train.indices).isdisjoint(test.indices))
            self.assertEqual(train[0][0].shape, (3, 64, 64))
            self.assertIn(train[0][1], range(8))
            official = load_celeba(Path("unused"), False, partition="official")
            self.assertEqual([dataset.split for dataset in official], ["train", "test"])
            with self.assertRaises(ValueError):
                load_celeba(Path("unused"), False, partition="unknown")


if __name__ == "__main__":
    unittest.main()
