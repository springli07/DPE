"""Train a local teacher, distill a student, and evaluate both."""

from pathlib import Path
from training.trainer import run_training
from training.distillation import distill
from utils.io import write_json, sha256


def run(config, train, test, device):
    output = Path(config["output"])
    teacher, teacher_metrics = run_training(config, train, test, device, output / "teacher",
                                           mode="supervised", which="teacher")
    student, student_metrics = distill(config, train, test, teacher, device, output / "student")
    summary = {"protocol": "local_supervised_distillation",
               "teacher": teacher_metrics, "student": student_metrics,
               "checkpoints": {which: sha256(output / which / "model.pt")
                               for which in ("teacher", "student")}}
    write_json(output / "summary.json", summary)
    return summary
