import tempfile
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

import torch
from torch.utils.data import TensorDataset, Subset, DataLoader
from config import read_config
from training.losses import training_loss
from training.trainer import run_training
from evaluation.accuracy import evaluate
from utils.checkpoint import load_checkpoint


class TrainingTests(unittest.TestCase):
    def test_soft_loss_and_teacher_gradient(self):
        student = torch.tensor([[2., -1.], [0., 1.]], requires_grad=True)
        teacher = torch.tensor([[1., 0.], [-2., 2.]], requires_grad=True)
        labels = torch.tensor([0, 1])
        hard = training_loss(student, labels, teacher, "hard")
        self.assertTrue(torch.allclose(hard, torch.nn.functional.cross_entropy(student, labels)))
        soft = training_loss(student, labels, teacher, "soft")
        soft.backward()
        self.assertIsNone(teacher.grad)
        self.assertIsNotNone(student.grad)
        equal = training_loss(teacher.detach(), labels, teacher.detach(), "soft")
        self.assertAlmostEqual(float(equal), 0, places=6)

    def test_checkpoint_determinism_counts_and_freeze(self):
        torch.manual_seed(4)
        dataset = TensorDataset(torch.rand(12, 1, 28, 28), torch.arange(12) % 10)
        train, test = Subset(dataset, list(range(8))), Subset(dataset, list(range(8, 12)))
        with tempfile.TemporaryDirectory() as tmp:
            config = read_config(overrides={"epochs": 1, "teacher_epochs": 1, "threads": 1, "batch_size": 4, "device": "cpu"})
            teacher, metadata = run_training(config, train, test, "cpu", Path(tmp)/"teacher", which="teacher")
            before = {k: v.clone() for k, v in teacher.state_dict().items()}
            _, first = run_training(config, train, test, "cpu", Path(tmp)/"one", teacher, "hard")
            _, second = run_training(config, train, test, "cpu", Path(tmp)/"two", teacher, "hard")
            a, record = load_checkpoint(Path(tmp)/"one/model.pt")
            b, _ = load_checkpoint(Path(tmp)/"two/model.pt")
            self.assertEqual(first, second)
            self.assertEqual(first["optimizer_updates"], 2)
            self.assertEqual(first["teacher_training_inputs"], 8)
            self.assertEqual(first["metrics"]["teacher_evaluation_inputs"], 4)
            for key in a.state_dict():
                self.assertTrue(torch.equal(a.state_dict()[key], b.state_dict()[key]))
            for key in before:
                self.assertTrue(torch.equal(before[key], teacher.state_dict()[key]))
            evaluated = evaluate(a, DataLoader(test, batch_size=4), teacher=teacher)
            self.assertEqual(first["metrics"], evaluated)

    def test_bad_config(self):
        for setting in ({"epochs": 0}, {"learning_rate": float("nan")}, {"train_limit": -1},
                        {"alpha": 1.1}, {"mode": "unrecognized"}):
            with self.assertRaises(ValueError):
                read_config(overrides=setting)

    def test_reject_nonfinite_teacher_loss(self):
        student = torch.zeros(2, 3, requires_grad=True)
        teacher = torch.full((2, 3), float("nan"))
        labels = torch.zeros(2, dtype=torch.long)
        for mode in ("hard", "soft"):
            with self.assertRaises(FloatingPointError):
                training_loss(student, labels, teacher, mode)

    def test_reject_nonfinite_checkpoint(self):
        from networks import build_model
        from utils.checkpoint import save_checkpoint
        with tempfile.TemporaryDirectory() as tmp:
            spec = {"name": "teacher_cnn", "num_classes": 10, "in_channels": 1, "image_size": 28}
            model = build_model(**spec)
            with torch.no_grad():
                next(model.parameters()).fill_(float("nan"))
            path = Path(tmp) / "invalid.pt"
            save_checkpoint(path, model, spec, {})
            with self.assertRaises(FloatingPointError):
                load_checkpoint(path)
