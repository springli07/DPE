"""Distillation using local teacher weights, not a remote prediction service."""

from training.trainer import run_training


def distill(config, train, test, teacher, device, output, mode=None):
    return run_training(config, train, test, device, output, teacher,
                        mode=mode or config["mode"], which="student")
