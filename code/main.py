"""Command-line entry for local training, distillation, extraction and audit."""

import argparse
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from config import read_config, device_for
from training.trainer import datasets_for, run_training
from utils.checkpoint import load_checkpoint
from utils.io import write_json, sha256
from datasets import DATASET_SPECS


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("train", "distill", "experiment", "ablation",
                                       "evaluate", "rules", "extract"))
    p.add_argument("--config", type=Path)
    p.add_argument("--data-root", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--dataset", choices=tuple(DATASET_SPECS))
    p.add_argument("--device", choices=("cpu", "cuda", "auto"))
    for flag in ("seed", "epochs", "teacher-epochs", "train-limit", "eval-limit",
                 "batch-size", "threads", "warm-limit", "queries", "candidates",
                 "candidate-pairs", "validation-per-side", "pool-limit",
                 "independent-points", "charts", "chart-attempts",
                 "chart-probes", "pseudo-points", "pseudo-repeats"):
        p.add_argument("--" + flag, type=int)
    p.add_argument("--event-fraction", type=float)
    p.add_argument("--synthesis-radius", type=float)
    p.add_argument("--download", action="store_true", default=None)
    p.add_argument("--mode", choices=("hard", "soft", "supervised"))
    p.add_argument("--preparation", choices=("replay", "charts"))
    p.add_argument("--teacher-checkpoint", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--student-checkpoint", type=Path)
    p.add_argument("--rule-bank", type=Path)
    return p


def checked_model(path, config, device):
    model, record = load_checkpoint(path, device)
    classes, channels, size = DATASET_SPECS[config["dataset"]]
    spec = record["model"]
    if (spec["num_classes"], spec["in_channels"], spec["image_size"]) != (classes, channels, size):
        raise ValueError("Checkpoint shape does not match the configured dataset")
    if record["metadata"]["dataset"] != config["dataset"]:
        raise ValueError("Checkpoint was trained for a different dataset")
    return model, record


def main():
    p = parser()
    args = vars(p.parse_args())
    command = args.pop("command")
    filename = args.pop("config")
    teacher_file = args.pop("teacher_checkpoint")
    model_file = args.pop("checkpoint")
    student_file = args.pop("student_checkpoint")
    rule_file = args.pop("rule_bank")
    args = {k: str(v) if isinstance(v, Path) else v for k, v in args.items()}
    try:
        config = read_config(filename, args)
        device = device_for(config)
        torch.set_num_threads(config["threads"])
        output = Path(config["output"])
        if output.exists() and any(output.iterdir()):
            raise ValueError("Output directory is not empty; choose a new --output directory")
        if command == "distill" and not teacher_file:
            raise ValueError("distill requires --teacher-checkpoint")
        if command in ("evaluate", "rules") and not model_file:
            raise ValueError(command + " requires --checkpoint")
        if command == "rules" and not rule_file:
            raise ValueError("rules requires --rule-bank")
        if command == "extract" and not teacher_file:
            raise ValueError("extract requires --teacher-checkpoint")
        train, test = datasets_for(config)
        if command == "train":
            _, result = run_training(config, train, test, device, output,
                                     mode="supervised", which="teacher")
        elif command == "distill":
            from training.distillation import distill
            teacher, _ = checked_model(teacher_file, config, device)
            _, result = distill(config, train, test, teacher, device, output)
            result["teacher_checkpoint_sha256"] = sha256(teacher_file)
            write_json(output / "metrics.json", result)
        elif command in ("experiment", "ablation"):
            if command == "experiment":
                from experiments.main_experiment import run
            else:
                from experiments.ablation import run
            result = run(config, train, test, device)
        elif command == "evaluate":
            from evaluation.accuracy import evaluate
            model, _ = checked_model(model_file, config, device)
            teacher = checked_model(teacher_file, config, device)[0] if teacher_file else None
            result = evaluate(model, DataLoader(test, batch_size=config["batch_size"]), device, teacher)
            result["checkpoint_sha256"] = sha256(model_file)
            write_json(output / "metrics.json", result)
        elif command == "rules":
            from algorithms.dpe import audit_rules
            model, _ = checked_model(model_file, config, device)
            result = audit_rules(rule_file, model, test, device, config["batch_size"])
            result.update({"checkpoint_sha256": sha256(model_file), "rule_bank_sha256": sha256(rule_file)})
            write_json(output / "metrics.json", result)
        else:
            from algorithms.extraction import (
                ExtractionConfig, ImageStudent, LabelOracle, extract_rules,
                evaluate_rules, materialize_inputs, model_label_function,
                prepare_student, propose_candidates, save_extraction)
            target, _ = checked_model(teacher_file, config, device)
            classes = DATASET_SPECS[config["dataset"]][0]
            _, channels, size = DATASET_SPECS[config["dataset"]]
            cfg = ExtractionConfig(
                validation_per_side=config["validation_per_side"],
                candidate_pairs=config["candidate_pairs"],
                candidate_keep=config["candidates"],
                preparation=config["preparation"],
                charts=config["charts"],
                chart_attempts=config["chart_attempts"],
                chart_probes=config["chart_probes"],
                pseudo_points=config["pseudo_points"],
                pseudo_repeats=config["pseudo_repeats"],
                synthesis_radius=config["synthesis_radius"],
                event_fraction=config["event_fraction"])
            label_function = model_label_function(
                target, device, (channels, size, size))
            oracle = LabelOracle(
                label_function, classes, config["queries"],
                output / "queries.csv")
            try:
                warm_limit = config["warm_limit"] or len(train)
                pool = materialize_inputs(test, config["pool_limit"])
                pool = pool.reshape(len(pool), -1)
                if student_file:
                    student, _ = checked_model(student_file, config, device)
                    student = ImageStudent(student, (channels, size, size))
                    for parameter in student.parameters():
                        parameter.requires_grad_(False)
                    student.eval()
                    preparation = {
                        "protocol": "loaded_frozen_student",
                        "warm_inputs": 0, "warm_queries": 0,
                        "training_exposures": 0, "optimizer_updates": 0,
                        "target_calls_during_student_training": 0,
                    }
                    charts = []
                else:
                    warm = materialize_inputs(train, warm_limit)
                    student, preparation, charts = prepare_student(
                        config, warm, oracle, device, pool=pool, cfg=cfg)
                proposals = propose_candidates(
                    student, pool, cfg,
                    np.random.default_rng(config["seed"] + 300000), device)
                rules, attempts = extract_rules(
                    oracle, student, proposals, cfg, device,
                    config["seed"] + 400000)
                result = save_extraction(
                    output, rules, attempts, oracle, preparation,
                    proposals, cfg, config["dataset"], charts=charts)
                result["teacher_checkpoint_sha256"] = sha256(teacher_file)
                if student_file:
                    result["student_checkpoint_sha256"] = sha256(student_file)
                result["independent_evaluation"] = evaluate_rules(
                    label_function, classes, rules, cfg,
                    np.random.default_rng(config["seed"] + 500000),
                    config["independent_points"])
                write_json(output / "metrics.json", result)
            finally:
                oracle.close()
    except (OSError, KeyError, ValueError, RuntimeError, FloatingPointError) as exc:
        p.exit(1, f"Error: {exc}\n")
    print(f"Completed {command}; output: {output}")


if __name__ == "__main__":
    main()
