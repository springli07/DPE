"""Black-box Distill--Probe--Extract for explicit local class-pair rules.

The target is exposed only through :class:`LabelOracle`, which accepts inputs
and returns one top-1 label per input. Every submitted input is charged, and a
hard cap stops the session before a batch would exceed the remaining budget.

Preparation queries warm inputs once and trains a frozen student on their
returned labels (natural-label replay). The student proposes crossings and
directions offline. Victim labels then locate each switch, orient the proposed
direction, and accept or reject the resulting half-space rule on fresh
directional samples. No target weights, logits, gradients, or architecture are
read by the extraction procedure.
"""

from collections import Counter
from dataclasses import asdict, dataclass
import csv
import hashlib
from itertools import cycle
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from algorithms.rules import RuleBank
from datasets import DATASET_SPECS
from networks import build_model
from training.trainer import model_spec
from utils.io import write_json
from utils.predictions import checked_logits
from utils.seed import set_seed


class QueryBudgetExceeded(RuntimeError):
    """A complete label batch would not fit in the remaining query budget."""

    def __init__(self, role, needed, remaining):
        super().__init__(
            f"Query budget exhausted during {role}: need {needed}, have {remaining}")
        self.role, self.needed, self.remaining = role, int(needed), int(remaining)


class ImageStudent(torch.nn.Module):
    """Adapt flattened geometry rows to a convolutional student's CHW input."""

    def __init__(self, model, input_shape):
        super().__init__()
        self.model = model
        self.input_shape = tuple(int(value) for value in input_shape)

    def forward(self, inputs):
        if inputs.ndim == 2:
            inputs = inputs.reshape(len(inputs), *self.input_shape)
        return self.model(inputs)


def canonical(inputs):
    """Return finite floating-point rows clipped to the image domain [0, 1]."""
    values = np.asarray(inputs, dtype=np.float64)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    if values.ndim != 2 or not values.size or not np.isfinite(values).all():
        raise ValueError("Expected nonempty finite input rows")
    return np.clip(values, 0.0, 1.0)


def unit(vector):
    vector = np.asarray(vector, dtype=np.float64).reshape(-1)
    length = float(np.linalg.norm(vector))
    return vector / length if np.isfinite(length) and length > 1e-12 else np.zeros_like(vector)


def jsonable(value):
    """Convert NumPy containers and scalars into strict-JSON values."""
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


class LabelOracle:
    """Counted top-1 interface with no cache and an optional transcript."""

    def __init__(self, label_function, num_classes, limit, ledger_path=None):
        if not callable(label_function):
            raise TypeError("label_function must be callable")
        if isinstance(num_classes, bool) or int(num_classes) < 2:
            raise ValueError("num_classes must be at least two")
        if isinstance(limit, bool) or int(limit) < 0:
            raise ValueError("limit must be a nonnegative integer")
        self._labels = label_function
        self.num_classes, self.limit = int(num_classes), int(limit)
        self.calls = self.requests = 0
        self.role_counts = Counter()
        self._file = self._writer = None
        if ledger_path is not None:
            path = Path(ledger_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            self._file = path.open("x", newline="", encoding="utf-8")
            self._writer = csv.DictWriter(
                self._file,
                fieldnames=("request_seq", "actual_seq", "role",
                            "input_sha256", "label"))
            self._writer.writeheader()

    @property
    def remaining(self):
        return self.limit - self.calls

    def reserve(self, count, role):
        if isinstance(count, bool) or int(count) < 0:
            raise ValueError("Batch size must be a nonnegative integer")
        if int(count) > self.remaining:
            raise QueryBudgetExceeded(role, int(count), self.remaining)

    def query(self, inputs, role):
        rows = canonical(inputs)
        self.reserve(len(rows), role)
        returned = np.asarray(self._labels(rows.copy()))
        valid = (returned.ndim == 1 and len(returned) == len(rows)
                 and np.issubdtype(returned.dtype, np.integer)
                 and np.all((returned >= 0) & (returned < self.num_classes)))
        ledger_labels = returned if valid else [""] * len(rows)
        for row, label in zip(rows, ledger_labels):
            self.calls += 1
            self.requests += 1
            if self._writer is not None:
                self._writer.writerow({
                    "request_seq": self.requests, "actual_seq": self.calls,
                    "role": role,
                    "input_sha256": hashlib.sha256(
                        np.asarray(row, dtype=np.float32).tobytes()).hexdigest(),
                    "label": int(label) if valid else ""})
        self.role_counts[role] += len(rows)
        if self._file is not None:
            self._file.flush()
        if not valid:
            raise ValueError(
                "The top-1 callable must return one integer label in [0, C) per input")
        return returned.astype(np.int64, copy=False)

    def one(self, input_row, role):
        return int(self.query(np.asarray(input_row).reshape(1, -1), role)[0])

    def summary(self):
        return {"actual_calls": self.calls, "requests": self.requests,
                "limit": self.limit, "remaining": self.remaining,
                "actual_calls_by_role": dict(sorted(self.role_counts.items()))}

    def close(self):
        if self._file is not None:
            self._file.close()
            self._file = self._writer = None


@dataclass(frozen=True)
class ExtractionConfig:
    """Fixed geometric and acceptance choices for one extraction session."""

    radius: float = 0.012
    orientation_radius: float = 0.012
    normal_probe_radius: float = 0.012
    validation_per_side: int = 40
    gate_balanced_accuracy: float = 0.8
    gate_min_class_fraction: float = 0.2
    bracket_tolerance: float = 1e-3
    max_bisections: int = 24
    search_radii: tuple = (0.015, 0.04, 0.09, 0.18, 0.30)
    candidate_pairs: int = 600
    candidate_keep: int = 24
    jitter: float = 0.012
    student_bisections: int = 24
    candidate_score_eta: float = 0.05
    dedup_anchor_radius: float = 0.024
    dedup_cosine: float = 0.995
    preparation: str = "replay"
    charts: int = 8
    chart_attempts: int = 32
    chart_probes: int = 16
    pseudo_points: int = 96
    pseudo_repeats: int = 2
    synthesis_radius: float = 0.012
    synthesis_tangent_std_multiplier: float = 0.35
    event_fraction: float = 0.5

    def __post_init__(self):
        for name in ("validation_per_side", "max_bisections", "candidate_pairs",
                     "candidate_keep", "student_bisections", "charts",
                     "chart_attempts", "chart_probes", "pseudo_points",
                     "pseudo_repeats"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("radius", "orientation_radius", "normal_probe_radius",
                     "bracket_tolerance", "jitter", "dedup_anchor_radius",
                     "synthesis_radius"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("gate_balanced_accuracy", "gate_min_class_fraction",
                     "candidate_score_eta", "dedup_cosine", "event_fraction"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must lie in [0, 1]")
        if self.preparation not in ("replay", "charts"):
            raise ValueError("preparation must be replay or charts")
        if (not np.isfinite(self.synthesis_tangent_std_multiplier)
                or self.synthesis_tangent_std_multiplier < 0):
            raise ValueError("synthesis_tangent_std_multiplier must be nonnegative")
        radii = tuple(float(value) for value in self.search_radii)
        if (not radii or list(radii) != sorted(set(radii))
                or any(not np.isfinite(value) or value <= 0 for value in radii)):
            raise ValueError("search_radii must be positive and strictly increasing")


def model_label_function(model, device, input_shape):
    """Expose a local checkpoint as a top-1-only callable for testing DPE."""
    model = model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    input_shape = tuple(int(value) for value in input_shape)

    def labels(inputs):
        with torch.inference_mode():
            rows = canonical(inputs).astype(np.float32)
            rows = rows.reshape(len(rows), *input_shape)
            values = torch.from_numpy(rows).to(device)
            return checked_logits(model, values).argmax(dim=1).cpu().numpy()

    return labels


def materialize_inputs(dataset, limit=None):
    """Stack samples from a dataset or subset without reading their labels."""
    if limit is not None and (isinstance(limit, bool) or int(limit) < 1):
        raise ValueError("limit must be a positive integer or None")
    count = len(dataset) if limit is None else min(int(limit), len(dataset))
    if not count:
        raise ValueError("Input dataset is empty")
    return torch.stack([dataset[index][0] for index in range(count)]).numpy()


def prepare_student(config, warm_inputs, oracle, device, epochs=None,
                    pool=None, cfg=None):
    """Query warm labels, optionally add chart pseudo-labels, then freeze."""
    images = np.asarray(warm_inputs, dtype=np.float32)
    if images.ndim == 2:
        _, channels, size = DATASET_SPECS[config["dataset"]]
        if images.shape[1] != channels * size * size:
            raise ValueError("Flattened warm inputs do not match the dataset shape")
        images = images.reshape(len(images), channels, size, size)
    if images.ndim != 4:
        raise ValueError("Warm inputs must have shape (N, C, H, W)")
    warm = canonical(images.reshape(len(images), -1)).astype(np.float32)
    if not len(warm):
        raise ValueError("Warm inputs are empty")
    if len(warm) > oracle.remaining:
        raise QueryBudgetExceeded("prepare_warm", len(warm), oracle.remaining)
    labels = oracle.query(warm, "prepare_warm")
    warm_calls = oracle.calls
    charts, chart_attempts = [], []
    if cfg is not None and cfg.preparation == "charts":
        if pool is None:
            raise ValueError("Chart preparation requires an unlabeled public pool")
        charts, chart_attempts = find_charts(
            oracle, pool, cfg,
            np.random.default_rng(int(config["seed"]) + 106000), "chart")
    chart_calls = oracle.calls - warm_calls
    chart_inputs = chart_labels = None
    if charts:
        chart_inputs, chart_labels = synthesize_chart_rows(
            np.random.default_rng(int(config["seed"]) + 107000), charts, cfg)
    epochs = int(config["epochs"] if epochs is None else epochs)
    if epochs < 1:
        raise ValueError("Student epochs must be positive")
    seed = int(config["seed"]) + 200000
    set_seed(seed)
    _, channels, size = DATASET_SPECS[config["dataset"]]
    student = ImageStudent(
        build_model(**model_spec(config, "student")), (channels, size, size)).to(device)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(images), torch.from_numpy(labels)),
        batch_size=int(config["batch_size"]), shuffle=True, num_workers=0,
        generator=torch.Generator().manual_seed(int(config["seed"])))
    chart_loader = None
    if chart_inputs is not None and len(chart_inputs):
        chart_loader = DataLoader(
            TensorDataset(torch.from_numpy(chart_inputs),
                          torch.from_numpy(chart_labels)),
            batch_size=int(config["batch_size"]), shuffle=True, num_workers=0,
            generator=torch.Generator().manual_seed(int(config["seed"]) + 1))
    event_fraction = (float(cfg.event_fraction)
                      if chart_loader is not None else 0.0)
    steps = (max(len(loader), len(chart_loader))
             if chart_loader is not None else len(loader))
    optimizer = torch.optim.Adam(
        student.parameters(), lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]), betas=(0.9, 0.999), eps=1e-8)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=float(config["min_learning_rate"]))
    history = []
    for epoch in range(epochs):
        student.train()
        total_loss = 0.0
        epoch_exposures = 0
        warm_batches = cycle(loader)
        chart_batches = cycle(chart_loader) if chart_loader is not None else None
        for _ in range(steps):
            inputs, targets = next(warm_batches)
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            warm_loss = torch.nn.functional.cross_entropy(
                student(inputs), targets)
            if chart_batches is None:
                loss = warm_loss
                batch_exposures = len(targets)
            else:
                chart_x, chart_y = next(chart_batches)
                chart_x, chart_y = chart_x.to(device), chart_y.to(device)
                chart_loss = torch.nn.functional.cross_entropy(
                    student(chart_x), chart_y)
                loss = ((1 - event_fraction) * warm_loss
                        + event_fraction * chart_loss)
                batch_exposures = len(targets) + len(chart_y)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite student training loss")
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * batch_exposures
            epoch_exposures += batch_exposures
        history.append({"epoch": epoch + 1,
                        "loss": total_loss / epoch_exposures,
                        "learning_rate": optimizer.param_groups[0]["lr"]})
        schedule.step()
    student.eval()
    for parameter in student.parameters():
        parameter.requires_grad_(False)
    metadata = {
        "protocol": ("chart_synthesis" if cfg is not None
                     and cfg.preparation == "charts"
                     else "natural_label_replay"),
        "warm_inputs": len(warm),
        "warm_queries": len(warm),
        "chart_queries": chart_calls,
        "accepted_charts": len(charts),
        "unique_charts": sum(chart["duplicate_of"] is None for chart in charts),
        "chart_attempts": [
            {key: row.get(key) for key in (
                "ident", "accepted", "unique", "reason",
                "attempt_actual_calls", "budget_needed", "budget_remaining")}
            for row in chart_attempts],
        "charts": [chart_summary(chart) for chart in charts],
        "pseudo_rows": (len(chart_inputs)
                        if chart_inputs is not None else 0),
        "pseudo_repeats": cfg.pseudo_repeats if cfg is not None else 0,
        "event_fraction": event_fraction,
        "training_exposures": epochs * (len(warm) + (
            len(chart_inputs) if chart_inputs is not None else 0)),
        "warm_training_exposures": epochs * len(warm),
        "chart_training_exposures": epochs * (
            len(chart_inputs) if chart_inputs is not None else 0),
        "optimizer_updates": epochs * steps,
        "epochs": epochs,
        "initialization_seed": seed,
        "history": history,
        "target_calls_during_student_training": 0,
    }
    return student, metadata, charts


def student_logits(student, inputs, device, batch_size=512):
    rows = canonical(inputs).astype(np.float32)
    outputs = []
    was_training = student.training
    student.eval()
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            values = student(
                torch.from_numpy(rows[start:start + batch_size]).to(device))
            if values.ndim != 2 or not torch.isfinite(values).all():
                raise ValueError("Student must return finite N x C logits")
            outputs.append(values.cpu().numpy())
    student.train(was_training)
    return np.concatenate(outputs).astype(np.float64)


def propose_candidates(student, pool, cfg, rng, device):
    """Rank offline student crossings as victim-probe proposals."""
    public = canonical(pool).astype(np.float32)
    if len(public) < 2:
        return []
    count = int(cfg.candidate_pairs)
    first = rng.integers(len(public), size=count)
    second = rng.integers(len(public), size=count)
    a = canonical(public[first].astype(np.float64)
                  + rng.normal(0.0, cfg.jitter, (count, public.shape[1])))
    b = canonical(public[second].astype(np.float64)
                  + rng.normal(0.0, cfg.jitter, (count, public.shape[1])))
    za, zb = student_logits(student, a, device), student_logits(student, b, device)
    if za.shape != zb.shape or za.shape[0] != len(a):
        raise ValueError("Student logits do not match the candidate endpoints")
    ca, cb = za.argmax(axis=1), zb.argmax(axis=1)
    keep = np.flatnonzero(ca != cb)
    if not len(keep):
        return []
    lo, hi = a[keep].copy(), b[keep].copy()
    c_minus, c_plus = ca[keep], cb[keep]
    alive = np.ones(len(keep), dtype=bool)
    for _ in range(cfg.student_bisections):
        active = np.flatnonzero(alive)
        if not len(active):
            break
        mids = canonical((lo[active] + hi[active]) / 2)
        stationary = (np.all(mids == lo[active], axis=1)
                      | np.all(mids == hi[active], axis=1))
        moving = active[~stationary]
        if not len(moving):
            break
        labels = student_logits(student, mids[~stationary], device).argmax(axis=1)
        for row, midpoint, label in zip(moving, mids[~stationary], labels):
            if label == c_minus[row]:
                lo[row] = midpoint
            elif label == c_plus[row]:
                hi[row] = midpoint
            else:
                alive[row] = False
    surviving = np.flatnonzero(alive)
    if not len(surviving):
        return []
    points = canonical((lo[surviving] + hi[surviving]) / 2)
    margins = student_logits(student, points, device)
    proposals = []
    for row, point, values in zip(surviving, points, margins):
        original = int(keep[row])
        crossing_margin = abs(float(values[c_plus[row]] - values[c_minus[row]]))
        endpoint_confidence = min(
            abs(float(za[original, c_plus[row]] - za[original, c_minus[row]])),
            abs(float(zb[original, c_plus[row]] - zb[original, c_minus[row]])))
        proposals.append({
            "p": point,
            "a": a[original],
            "b": b[original],
            "c_minus": int(c_minus[row]),
            "c_plus": int(c_plus[row]),
            "student_crossing_margin": crossing_margin,
            "endpoint_confidence": endpoint_confidence,
            "score": crossing_margin - cfg.candidate_score_eta * endpoint_confidence,
        })
    proposals.sort(key=lambda row: row["score"])
    return proposals[:cfg.candidate_keep]


def refine_pair(oracle, lo, hi, c_minus, c_plus, cfg, role):
    """Pair-preserving bisection; a third midpoint class rejects the bracket."""
    lo, hi = canonical(lo)[0], canonical(hi)[0]
    result = {"lo": lo, "hi": hi, "c_minus": int(c_minus),
              "c_plus": int(c_plus), "verified": False,
              "reason": "same_class_endpoints", "bisections": 0}
    if c_minus == c_plus:
        return result
    result["reason"] = "bracket_too_wide"
    for _ in range(cfg.max_bisections):
        if np.linalg.norm(hi - lo) <= cfg.bracket_tolerance:
            break
        midpoint = canonical((lo + hi) / 2)[0]
        if np.array_equal(midpoint, lo) or np.array_equal(midpoint, hi):
            result["reason"] = "floating_point_stall"
            break
        label = oracle.one(midpoint, role + "_bisection")
        result["bisections"] += 1
        if label == c_minus:
            lo = midpoint
        elif label == c_plus:
            hi = midpoint
        else:
            result.update(lo=lo, hi=hi, reason="third_class_midpoint",
                          third_class=int(label), rejected_midpoint=midpoint)
            return result
    width = float(np.linalg.norm(hi - lo))
    result.update(lo=lo, hi=hi, p=canonical((lo + hi) / 2)[0],
                  bracket_width=width,
                  verified=width <= cfg.bracket_tolerance,
                  reason="verified" if width <= cfg.bracket_tolerance
                  else result["reason"])
    return result


def locate_candidate(oracle, candidate, cfg, role):
    """Expand a victim bracket around a student crossing, then refine it."""
    point = canonical(candidate["p"])[0]
    direction = unit(np.asarray(candidate["b"]) - candidate["a"])
    if np.linalg.norm(direction) < 0.5:
        return None
    for radius in cfg.search_radii:
        lo = canonical(point - radius * direction)[0]
        hi = canonical(point + radius * direction)[0]
        if np.array_equal(lo, hi):
            continue
        labels = oracle.query(np.stack((lo, hi)), role + "_search")
        if labels[0] != labels[1]:
            return refine_pair(oracle, lo, hi, int(labels[0]), int(labels[1]),
                               cfg, role)
    return None


def student_direction(student, anchor, c_minus, c_plus, device):
    """Normalize the student margin gradient at the victim anchor."""
    values = torch.from_numpy(
        canonical(anchor).astype(np.float32)).to(device).requires_grad_(True)
    student.eval()
    with torch.enable_grad():
        logits = student(values)
        if (logits.ndim != 2 or logits.shape[0] != 1
                or max(c_minus, c_plus) >= logits.shape[1]):
            raise ValueError("Student output does not contain the victim class pair")
        margin = logits[0, c_plus] - logits[0, c_minus]
        gradient, = torch.autograd.grad(margin, values)
    return unit(gradient.detach().cpu().numpy().reshape(-1)), float(margin.detach())


def orient_direction(oracle, anchor, normal, c_minus, c_plus, cfg, role):
    """Use two victim labels to fix the normal's sign, or reject."""
    negative = canonical(anchor - cfg.orientation_radius * normal)[0]
    positive = canonical(anchor + cfg.orientation_radius * normal)[0]
    if np.array_equal(negative, positive):
        return None, {"reason": "orientation_clipped_to_one_point"}
    y_negative, y_positive = map(
        int, oracle.query(np.stack((negative, positive)), role + "_orientation"))
    evidence = {"negative_label": y_negative, "positive_label": y_positive,
                "negative_input": negative, "positive_input": positive}
    if (y_negative, y_positive) == (c_minus, c_plus):
        return normal, evidence
    if (y_negative, y_positive) == (c_plus, c_minus):
        return -normal, evidence
    evidence["reason"] = ("orientation_third_class"
                          if y_negative not in (c_minus, c_plus)
                          or y_positive not in (c_minus, c_plus)
                          else "orientation_no_class_pair_transition")
    return None, evidence


def paired_class_normal(oracle, rng, anchor, c_minus, c_plus, cfg, role):
    """Estimate a chart seed normal from paired victim labels."""
    directions = rng.normal(size=(cfg.chart_probes, len(anchor)))
    directions /= np.maximum(
        np.linalg.norm(directions, axis=1, keepdims=True), 1e-12)
    positive = canonical(anchor + cfg.normal_probe_radius * directions)
    negative = canonical(anchor - cfg.normal_probe_radius * directions)
    rows = np.empty((2 * cfg.chart_probes, len(anchor)), dtype=np.float64)
    rows[0::2], rows[1::2] = positive, negative
    labels = oracle.query(rows, role + "_normal").reshape(-1, 2)
    forward = (labels[:, 0] == c_plus) & (labels[:, 1] == c_minus)
    reverse = (labels[:, 0] == c_minus) & (labels[:, 1] == c_plus)
    informative = forward | reverse
    signs = forward.astype(np.float64) - reverse.astype(np.float64)
    if not informative.any():
        return np.zeros_like(anchor), {
            "probes": cfg.chart_probes, "informative_pairs": 0,
            "third_class_pairs": int(np.sum(
                ~np.isin(labels, (c_minus, c_plus)).all(axis=1)))}
    contributions = signs[:, None] * (positive - negative)
    estimate = unit(contributions[informative].mean(axis=0))
    return estimate, {
        "probes": cfg.chart_probes,
        "informative_pairs": int(informative.sum()),
        "third_class_pairs": int(np.sum(
            ~np.isin(labels, (c_minus, c_plus)).all(axis=1))),
        "normal_estimator": "mean_signed_paired_displacement",
    }


def synthesize_samples(rng, anchor, normal, cfg):
    """Chart pseudo-labels use the pre-clipping signed normal coordinate."""
    points = cfg.pseudo_points
    tangent = rng.normal(size=(points, len(anchor)))
    tangent -= (tangent @ normal)[:, None] * normal
    tangent /= np.maximum(
        np.linalg.norm(tangent, axis=1, keepdims=True), 1e-12)
    alpha = rng.uniform(-cfg.synthesis_radius, cfg.synthesis_radius, points)
    beta = rng.normal(
        0.0, cfg.synthesis_tangent_std_multiplier * cfg.synthesis_radius, points)
    raw = anchor + alpha[:, None] * normal + beta[:, None] * tangent
    return canonical(raw), (alpha >= 0).astype(np.int64), {
        "alpha": alpha, "beta": beta,
        "preclip_side": (alpha >= 0).astype(np.int64), "raw_x": raw}


def synthesize_chart_rows(rng, charts, cfg):
    """Stack repeated pseudo-label rows for every unique chart."""
    inputs, labels = [], []
    for chart in charts:
        rows, side, _ = synthesize_samples(
            rng, chart["anchor"], chart["normal"], cfg)
        values = np.where(
            side == 0, chart["c_minus"], chart["c_plus"]).astype(np.int64)
        for _ in range(cfg.pseudo_repeats):
            inputs.append(rows)
            labels.append(values)
    if not inputs:
        dimension = len(charts[0]["anchor"]) if charts else 0
        return np.empty((0, dimension), np.float32), np.empty(0, np.int64)
    return (np.concatenate(inputs).astype(np.float32),
            np.concatenate(labels))


def chart_summary(chart):
    validation = chart["validation"]
    return {
        "ident": chart["ident"],
        "c_minus": chart["c_minus"],
        "c_plus": chart["c_plus"],
        "anchor": chart["anchor"].tolist(),
        "normal": chart["normal"].tolist(),
        "validation": {
            key: validation[key] for key in (
                "accepted", "reason", "balanced_accuracy", "rule_pf",
                "positive_rate", "negative_count", "positive_count",
                "third_class_count", "trace_bounds")
            if key in validation},
        "bracket_width": chart["bracket"].get("bracket_width"),
    }


def _chart_attempt(row, oracle, public, cfg, rng, ident, charts):
    first, second = rng.integers(len(public), size=2)
    a = canonical(public[first] + rng.normal(
        0.0, cfg.jitter, public.shape[1]))[0]
    b = canonical(public[second] + rng.normal(
        0.0, cfg.jitter, public.shape[1]))[0]
    labels = oracle.query(np.stack((a, b)), ident + "_endpoint")
    row["endpoint_labels"] = labels.tolist()
    if labels[0] == labels[1]:
        row["reason"] = "same_label_endpoints"
        return
    bracket = refine_pair(
        oracle, a, b, int(labels[0]), int(labels[1]), cfg, ident)
    row["bracket"] = bracket
    if not bracket["verified"]:
        row["reason"] = bracket["reason"]
        return
    anchor = bracket["p"]
    c_minus, c_plus = bracket["c_minus"], bracket["c_plus"]
    normal, evidence = paired_class_normal(
        oracle, rng, anchor, c_minus, c_plus, cfg, ident)
    row["paired_normal"] = evidence
    if np.linalg.norm(normal) < 0.5:
        row["reason"] = "zero_paired_normal"
        return
    oriented, orientation = orient_direction(
        oracle, anchor, normal, c_minus, c_plus, cfg, ident)
    row["orientation"] = orientation
    if oriented is None:
        row["reason"] = orientation["reason"]
        return
    validation = validate_rule(
        oracle, anchor, oriented, c_minus, c_plus, cfg, rng, ident)
    row["validation"] = {
        key: value for key, value in validation.items()
        if key not in ("inputs", "labels", "predictions", "proposed_sides")}
    if not validation["accepted"]:
        row["reason"] = validation["reason"]
        return
    duplicate = duplicate_of(anchor, oriented, c_minus, c_plus, charts, cfg)
    chart = {
        "ident": ident, "anchor": anchor, "normal": oriented,
        "c_minus": c_minus, "c_plus": c_plus,
        "validation": validation, "bracket": bracket,
        "duplicate_of": duplicate,
    }
    if duplicate is None:
        charts.append(chart)
    row.update(accepted=True, unique=duplicate is None,
               duplicate_of=duplicate,
               reason="accepted" if duplicate is None else "accepted_duplicate")


def find_charts(oracle, pool, cfg, rng, role="chart"):
    """Discover and validate preparation charts from unlabeled public inputs."""
    public = canonical(pool).astype(np.float32)
    charts, attempts = [], []
    if len(public) < 2 or cfg.charts < 1:
        return charts, attempts
    for index in range(cfg.chart_attempts):
        if len(charts) >= cfg.charts:
            break
        ident = f"{role}_{index:04d}"
        start = oracle.calls
        row = {"ident": ident, "accepted": False, "unique": False,
               "reason": "not_attempted", "actual_calls_start": start}
        try:
            _chart_attempt(row, oracle, public, cfg, rng, ident, charts)
        except QueryBudgetExceeded as error:
            row.update(reason="insufficient_budget_" + error.role,
                       budget_needed=error.needed,
                       budget_remaining=error.remaining,
                       actual_calls_end=oracle.calls,
                       attempt_actual_calls=oracle.calls - start)
            attempts.append(row)
            break
        row.update(actual_calls_end=oracle.calls,
                   attempt_actual_calls=oracle.calls - start)
        attempts.append(row)
    return charts, attempts


def directional_samples(rng, anchor, normal, cfg):
    """Draw the paper's two-sided validation inputs, v per proposed side."""
    count = cfg.validation_per_side
    dimension = len(anchor)
    rows, sides = [], []
    for side in (-1, 1):
        radii = rng.uniform(0.05 * cfg.radius, cfg.radius, size=count)
        tangent = rng.normal(size=(count, dimension))
        tangent -= (tangent @ normal)[:, None] * normal
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-12)
        amplitude = rng.normal(0.0, 0.25 * cfg.radius, size=count)
        rows.append(canonical(
            anchor + side * radii[:, None] * normal
            + amplitude[:, None] * tangent))
        sides.append(np.full(count, side, dtype=np.int64))
    return np.concatenate(rows), np.concatenate(sides)


def rule_prediction(inputs, anchor, normal, c_minus, c_plus):
    signs = (canonical(inputs) - anchor) @ normal >= 0
    return np.where(signs, c_plus, c_minus).astype(np.int64)


def validate_rule(oracle, anchor, normal, c_minus, c_plus, cfg, rng, role):
    """Query fresh two-sided inputs and apply the balanced-accuracy gate."""
    inputs, sides = directional_samples(rng, anchor, normal, cfg)
    start = oracle.calls
    labels = oracle.query(inputs, role + "_validation")
    predictions = rule_prediction(inputs, anchor, normal, c_minus, c_plus)
    record = {
        "inputs": inputs, "labels": labels, "predictions": predictions,
        "proposed_sides": sides,
        "trace_bounds": (start + 1, oracle.calls),
        "points": len(labels),
        "third_class_count": int(np.sum(~np.isin(labels, (c_minus, c_plus)))),
    }
    if record["third_class_count"]:
        record.update(accepted=False, reason="validation_third_class")
        return record
    negative = labels == c_minus
    positive = labels == c_plus
    if not negative.any() or not positive.any():
        record.update(accepted=False, reason="validation_missing_class")
        return record
    recall_negative = float(np.mean(predictions[negative] == c_minus))
    recall_positive = float(np.mean(predictions[positive] == c_plus))
    balanced = (recall_negative + recall_positive) / 2
    positive_rate = float(positive.mean())
    record.update({
        "balanced_accuracy": balanced,
        "rule_pf": float(np.mean(predictions == labels)),
        "positive_rate": positive_rate,
        "negative_count": int(negative.sum()),
        "positive_count": int(positive.sum()),
        "recall_negative": recall_negative,
        "recall_positive": recall_positive,
    })
    accepted = (balanced >= cfg.gate_balanced_accuracy
                and cfg.gate_min_class_fraction <= positive_rate
                <= 1 - cfg.gate_min_class_fraction)
    record.update(accepted=accepted,
                  reason="accepted" if accepted else "validation_gate_rejected")
    return record


def uniform_ball_samples(rng, anchor, radius, count):
    """Draw uniformly from the Euclidean ball clipped to the input domain."""
    direction = rng.normal(size=(count, len(anchor)))
    direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-12)
    radii = radius * rng.random(count) ** (1.0 / len(anchor))
    return canonical(anchor + radii[:, None] * direction)


def evaluate_rules(label_function, num_classes, rules, cfg, rng, points=128):
    """Independent ball-sampled fidelity, charged outside the acquisition cap."""
    if isinstance(points, bool) or not isinstance(points, int) or points < 1:
        raise ValueError("Independent evaluation points must be a positive integer")
    if not rules:
        return {"rules": 0, "points_per_rule": points, "actual_calls": 0,
                "mean_rule_pf": None, "mean_balanced_accuracy": None}
    oracle = LabelOracle(label_function, num_classes, len(rules) * points)
    per_rule = []
    for rule in rules:
        inputs = uniform_ball_samples(
            rng, rule["anchor"], cfg.radius, points)
        labels = oracle.query(inputs, rule["ident"] + "_independent")
        predictions = rule_prediction(
            inputs, rule["anchor"], rule["normal"],
            rule["c_minus"], rule["c_plus"])
        negative = labels == rule["c_minus"]
        positive = labels == rule["c_plus"]
        recall_negative = (float(np.mean(predictions[negative] == rule["c_minus"]))
                          if negative.any() else None)
        recall_positive = (float(np.mean(predictions[positive] == rule["c_plus"]))
                          if positive.any() else None)
        balanced = (None if recall_negative is None or recall_positive is None
                    else (recall_negative + recall_positive) / 2)
        per_rule.append({
            "ident": rule["ident"],
            "c_minus": rule["c_minus"],
            "c_plus": rule["c_plus"],
            "rule_pf": float(np.mean(predictions == labels)),
            "balanced_accuracy": balanced,
            "negative_count": int(negative.sum()),
            "positive_count": int(positive.sum()),
            "third_class_count": int(np.sum(~np.isin(
                labels, (rule["c_minus"], rule["c_plus"])))),
        })
    oracle.close()
    balanced_values = [
        row["balanced_accuracy"] for row in per_rule
        if row["balanced_accuracy"] is not None]
    return {
        "rules": len(per_rule),
        "points_per_rule": points,
        "actual_calls": oracle.calls,
        "mean_rule_pf": float(np.mean([row["rule_pf"] for row in per_rule])),
        "mean_balanced_accuracy": (float(np.mean(balanced_values))
                                   if balanced_values else None),
        "per_rule": per_rule,
    }


def duplicate_of(anchor, normal, c_minus, c_plus, rules, cfg):
    for rule in rules:
        same = (c_minus, c_plus) == (rule["c_minus"], rule["c_plus"])
        reverse = (c_minus, c_plus) == (rule["c_plus"], rule["c_minus"])
        if not (same or reverse):
            continue
        cosine = float(np.dot(normal, rule["normal"])) * (1 if same else -1)
        if (np.linalg.norm(anchor - rule["anchor"]) <= cfg.dedup_anchor_radius
                and cosine >= cfg.dedup_cosine):
            return rule["ident"]
    return None


def extract_rules(oracle, student, candidates, cfg, device, seed):
    """Run Probe + Extract over ranked candidates under the shared cap."""
    rng = np.random.default_rng(seed)
    rules, attempts = [], []
    for index, candidate in enumerate(candidates):
        ident = f"rule_{index:04d}"
        start = oracle.calls
        row = {"ident": ident, "accepted": False, "unique": False,
               "reason": "not_attempted", "candidate_score": candidate["score"],
               "actual_calls_start": start}
        try:
            _attempt_candidate(row, oracle, student, candidate, cfg, device,
                               ident, rng, rules)
        except QueryBudgetExceeded as error:
            row.update(reason="insufficient_budget_" + error.role,
                       budget_needed=error.needed,
                       budget_remaining=error.remaining)
            attempts.append(row)
            break
        row.update(actual_calls_end=oracle.calls,
                   attempt_actual_calls=oracle.calls - start)
        attempts.append(row)
    return rules, attempts


def _attempt_candidate(row, oracle, student, candidate, cfg, device,
                       ident, rng, rules):
    """Fill one attempt record; caller owns accounting and budget handling."""
    bracket = locate_candidate(oracle, candidate, cfg, ident)
    if bracket is None:
        row["reason"] = "no_victim_class_pair_bracket"
        return
    row["bracket"] = bracket
    if not bracket["verified"]:
        row["reason"] = bracket["reason"]
        return
    anchor = bracket["p"]
    c_minus, c_plus = bracket["c_minus"], bracket["c_plus"]
    normal, margin = student_direction(student, anchor, c_minus, c_plus, device)
    row.update(student_margin_at_victim_anchor=margin)
    if np.linalg.norm(normal) < 0.5:
        row["reason"] = "zero_student_direction"
        return
    oriented, evidence = orient_direction(
        oracle, anchor, normal, c_minus, c_plus, cfg, ident)
    row["orientation"] = evidence
    if oriented is None:
        row["reason"] = evidence["reason"]
        return
    validation = validate_rule(
        oracle, anchor, oriented, c_minus, c_plus, cfg, rng, ident)
    row["validation"] = {
        key: value for key, value in validation.items()
        if key not in ("inputs", "labels", "predictions", "proposed_sides")}
    if not validation["accepted"]:
        row["reason"] = validation["reason"]
        return
    duplicate = duplicate_of(anchor, oriented, c_minus, c_plus, rules, cfg)
    rule = {
        "ident": ident, "anchor": anchor, "normal": oriented,
        "c_minus": c_minus, "c_plus": c_plus,
        "validation": validation, "bracket": bracket,
        "duplicate_of": duplicate, "accepted_at_calls": oracle.calls,
    }
    if duplicate is None:
        rules.append(rule)
    row.update(accepted=True, unique=duplicate is None,
               duplicate_of=duplicate,
               reason="accepted" if duplicate is None else "accepted_duplicate")


def save_extraction(output, rules, attempts, oracle, preparation,
                    candidates, cfg, dataset, charts=None):
    """Write the rule bank, validation rows, query transcript and metrics."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if charts:
        RuleBank(
            np.stack([chart["anchor"] for chart in charts]),
            np.stack([chart["normal"] for chart in charts]),
            np.array([[chart["c_minus"], chart["c_plus"]] for chart in charts]),
            np.full(len(charts), cfg.radius),
        ).save(output / "charts.npz")
        write_json(output / "chart_metrics.json",
                   jsonable([chart_summary(chart) for chart in charts]))
    if rules:
        RuleBank(
            np.stack([rule["anchor"] for rule in rules]),
            np.stack([rule["normal"] for rule in rules]),
            np.array([[rule["c_minus"], rule["c_plus"]] for rule in rules]),
            np.full(len(rules), cfg.radius),
        ).save(output / "rules.npz")
        np.savez_compressed(
            output / "validation_samples.npz",
            rule_index=np.concatenate([
                np.full(len(rule["validation"]["labels"]), index, dtype=np.int64)
                for index, rule in enumerate(rules)]),
            inputs=np.concatenate([rule["validation"]["inputs"] for rule in rules]),
            labels=np.concatenate([rule["validation"]["labels"] for rule in rules]),
            predictions=np.concatenate([
                rule["validation"]["predictions"] for rule in rules]),
            proposed_sides=np.concatenate([
                rule["validation"]["proposed_sides"] for rule in rules]),
        )
    metrics = {
        "protocol": "black_box_top1_distill_probe_extract",
        "dataset": dataset,
        "query_budget": oracle.limit,
        "oracle": oracle.summary(),
        "preparation": preparation,
        "candidate_proposals": len(candidates),
        "chart_bank": len(charts) if charts else 0,
        "accepted_rules": sum(1 for row in attempts if row["accepted"]),
        "unique_rules": len(rules),
        "attempts": attempts,
        "config": asdict(cfg),
        "accounting": {
            "warm_queries": preparation.get("warm_queries", 0),
            "online_calls": oracle.calls - preparation.get("warm_queries", 0),
            "actual_calls": oracle.calls,
            "training_exposures": preparation.get("training_exposures", 0),
        },
    }
    metrics = jsonable(metrics)
    write_json(output / "metrics.json", metrics)
    return metrics
