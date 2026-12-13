"""Compare local supervised, hard-label and soft-label student training.

These are new supervision comparisons, not the 21 archived Table IX arms.
"""

from pathlib import Path
from training.trainer import run_training
from utils.io import write_json, sha256


def run(config, train, test, device):
    output = Path(config["output"])
    teacher, teacher_metrics = run_training(config, train, test, device, output / "teacher",
                                           mode="supervised", which="teacher")
    summary = {"protocol": "local_supervision_ablation",
               "teacher": teacher_metrics, "students": {}, "checkpoints": {}}
    for mode in ("supervised", "hard", "soft"):
        _, metadata = run_training(config, train, test, device, output / mode,
                                   teacher=teacher, mode=mode, which="student")
        summary["students"][mode] = metadata
        summary["checkpoints"][mode] = sha256(output / mode / "model.pt")
    write_json(output / "summary.json", summary)
    return summary
