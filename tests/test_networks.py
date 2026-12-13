"""Verify network interfaces, gradients, and the reported Fashion-MNIST sizes."""

from pathlib import Path
import sys
import unittest

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from networks import build_model


class NetworkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def test_paper_cnn_architecture(self):
        specs = [("teacher_cnn", (16, 32), (3, 3), 96, 156394),
                 ("student_cnn", (12, 24), (5, 3), 64, 78906)]
        for name, widths, kernels, hidden, count in specs:
            with self.subTest(name=name):
                model = build_model(name)
                convs = [layer for layer in model if isinstance(layer, nn.Conv2d)]
                self.assertEqual(tuple(layer.out_channels for layer in convs), widths)
                self.assertEqual(tuple(layer.kernel_size[0] for layer in convs), kernels)
                self.assertEqual(model[-3].out_features, hidden)
                self.assertEqual(sum(p.numel() for p in model.parameters()), count)
                self.assertFalse(any(isinstance(layer, (nn.BatchNorm2d, nn.Dropout)) for layer in model))

    def test_all_factories_forward_backward_and_update(self):
        for name in ("teacher_cnn", "student_cnn", "mlp", "resnet18", "resnet34"):
            with self.subTest(name=name):
                torch.manual_seed(12)
                model = build_model(name)
                initial = next(model.parameters()).detach().clone()
                output = model(torch.rand(2, 1, 28, 28))
                self.assertEqual(output.shape, (2, 10))
                self.assertTrue(torch.isfinite(output).all())
                loss = nn.functional.cross_entropy(output, torch.tensor([2, 5]))
                loss.backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
                optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
                optimizer.step()
                self.assertFalse(torch.equal(initial, next(model.parameters())))

    def test_rgb_and_nonmultiple_image_size(self):
        for name in ("teacher_cnn", "student_cnn", "mlp", "resnet18", "resnet34"):
            with self.subTest(name=name):
                model = build_model(name, num_classes=8, in_channels=3, image_size=31).eval()
                with torch.no_grad():
                    output = model(torch.rand(1, 3, 31, 31))
                self.assertEqual(output.shape, (1, 8))
                if name.startswith("resnet"):
                    self.assertEqual(model.conv1.kernel_size, (3, 3))
                    self.assertEqual(model.conv1.stride, (1, 1))
                    self.assertIsInstance(model.maxpool, nn.Identity)

    def test_invalid_model_inputs(self):
        for params in ({"name": "unknown"}, {"name": "mlp", "num_classes": 1},
                       {"name": "mlp", "in_channels": 0}, {"name": "mlp", "image_size": 3}):
            with self.subTest(params=params), self.assertRaises(ValueError):
                build_model(**params)


if __name__ == "__main__":
    unittest.main()
