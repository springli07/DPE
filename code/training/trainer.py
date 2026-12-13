"""Deterministic training on declared samples with explicit checkpoint metadata."""

from pathlib import Path
import torch
from torch.utils.data import DataLoader, Subset
from datasets import load_datasets, DATASET_SPECS
from evaluation.accuracy import evaluate
from networks import build_model
from training.losses import training_loss
from utils.checkpoint import save_checkpoint
from utils.io import write_json
from utils.logger import write_history
from utils.seed import set_seed


def datasets_for(config):
    train, test = load_datasets(config["dataset"], config["data_root"], config["download"])
    for key, dataset in (("train_limit", train), ("eval_limit", test)):
        if config[key] is not None and config[key] > len(dataset):
            raise ValueError(f"{key} exceeds available dataset size")
    # Fixed selection per seed; student arms use exactly the same base inputs.
    generator = torch.Generator().manual_seed(config["seed"])
    train_ids = torch.randperm(len(train), generator=generator)
    test_ids = torch.randperm(len(test), generator=generator)
    n_train = config["train_limit"] or len(train)
    n_test = config["eval_limit"] or len(test)
    return Subset(train, train_ids[:n_train].tolist()), Subset(test, test_ids[:n_test].tolist())


def model_spec(config, which):
    classes, channels, size = DATASET_SPECS[config["dataset"]]
    return {"name": config[which], "num_classes": classes,
            "in_channels": channels, "image_size": size}


def run_training(config, train, test, device, output, teacher=None, mode="supervised", which="student"):
    if mode != "supervised" and teacher is None:
        raise ValueError("A local teacher checkpoint is required for distillation")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(config["threads"])
    init_seed = config["seed"] if which == "teacher" else config["seed"] + 200000
    set_seed(init_seed)
    spec = model_spec(config, which)
    model = build_model(**spec).to(device)
    generator = torch.Generator().manual_seed(config["seed"])
    loader = DataLoader(train, batch_size=config["batch_size"], shuffle=True,
                        num_workers=0, generator=generator)
    evaluation = DataLoader(test, batch_size=config["batch_size"], shuffle=False, num_workers=0)
    if not len(train) or not len(test):
        raise ValueError("Training and evaluation datasets must be non-empty")
    if teacher is not None:
        teacher = teacher.to(device).eval()
        for param in teacher.parameters():
            param.requires_grad_(False)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"],
                                 weight_decay=config["weight_decay"], betas=(0.9, 0.999), eps=1e-8)
    epochs = config["teacher_epochs"] if which == "teacher" else config["epochs"]
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=config["min_learning_rate"])
    history = []
    teacher_training_inputs = optimizer_updates = 0
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            teacher_logits = None
            if mode != "supervised":
                with torch.inference_mode():
                    teacher_logits = teacher(inputs)
                # Convert inference tensors before using them in autograd losses.
                teacher_logits = teacher_logits.clone()
                teacher_training_inputs += len(inputs)
            optimizer.zero_grad(set_to_none=True)
            loss = training_loss(model(inputs), labels, teacher_logits,
                                 mode, config["temperature"], config["alpha"])
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            loss.backward()
            optimizer.step()
            optimizer_updates += 1
            total_loss += float(loss.detach()) * len(inputs)
        row = {"epoch": epoch + 1, "loss": total_loss / len(train),
               "learning_rate": optimizer.param_groups[0]["lr"]}
        history.append(row)
        schedule.step()
        print(f"{mode}: epoch {epoch+1}/{epochs}, loss={row['loss']:.6f}", flush=True)
    metrics = evaluate(model, evaluation, device, teacher=teacher)
    metadata = {"dataset": config["dataset"], "seed": config["seed"], "initialization_seed": init_seed,
                "mode": mode, "epochs": epochs, "train_samples": len(train),
                "optimizer_updates": optimizer_updates, "training_exposures": epochs * len(train),
                "teacher_training_inputs": teacher_training_inputs,
                "protocol": "local_supervised_distillation", "metrics": metrics}
    model.eval()
    save_checkpoint(output / "model.pt", model, spec, metadata)
    write_json(output / "metrics.json", metadata)
    write_json(output / "config.json", config)
    write_json(output / "split_ids.json",
               {"train": list(train.indices), "evaluation": list(test.indices)})
    write_history(output / "history.csv", history)
    return model, metadata
