#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared evaluation utilities for CF-RationalePLM experiments.

This module is intentionally independent of the dataset and model modules. Both
``train_val.py`` and ``test.py`` can import its functions.

Main features
-------------
* Exactly three primary reporting metrics per DeepProtein dataset.
* Validation-only threshold selection for binary tasks.
* Prediction CSV construction and saving.
* Counterfactual faithfulness measurements.
* Runtime, CPU RAM, and CUDA peak-memory monitoring.
* Bootstrap confidence intervals and paired statistical tests.
* Reproducible three-seed setup and mean/SD/95% CI aggregation.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import threading
import time
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

try:
    import torch
except ImportError:  # Allows CPU-only metric use.
    torch = None  # type: ignore[assignment]

try:
    import psutil
except ImportError:  # ResourceMonitor still works without CPU RSS sampling.
    psutil = None  # type: ignore[assignment]


# =============================================================================
# Reproducibility and reporting configuration
# =============================================================================

DEFAULT_SEEDS: tuple[int, int, int] = (42, 43, 44)
DEFAULT_N_BOOTSTRAP = 1_000
DEFAULT_CONFIDENCE = 0.95

# Exactly three headline metrics per dataset. Additional diagnostic values such
# as confusion-matrix counts are still saved, but only these three are used in
# benchmark summary tables and seed aggregation.
DATASET_METRICS: dict[str, tuple[str, str, str]] = {
    "Betalactamase": ("spearman", "mae", "rmse"),
    "BinarySubcellular": ("pr_auc", "f1", "mcc"),
    "Crispr": ("mae", "r2", "rmse"),
    "Fold": ("accuracy", "macro_f1", "balanced_accuracy"),
    "HumanPPI": ("pr_auc", "f1", "mcc"),
    "IEDB": ("roc_auc", "pr_auc", "macro_f1"),
    "PDB": ("roc_auc", "pr_auc", "macro_f1"),
    "PPIAffinity": ("r2", "mae", "rmse"),
    "Solubility": ("pr_auc", "f1", "mcc"),
    "Stability": ("spearman", "mae", "rmse"),
    "YeastPPI": ("pr_auc", "f1", "mcc"),
    "chen": ("mae", "r2", "rmse"),
    "fluorescence": ("spearman", "mae", "rmse"),
    "liberis": ("roc_auc", "pr_auc", "macro_f1"),
    "secondary_structure": ("accuracy", "macro_f1", "balanced_accuracy"),
    "subcellular": ("accuracy", "macro_f1", "balanced_accuracy"),
    "tap": ("mean_mae", "mean_r2", "mean_rmse"),
}

ALIASES = {name.lower(): name for name in DATASET_METRICS}
ALIASES.update({
    "beta": "Betalactamase",
    "binary_subcellular": "BinarySubcellular",
    "human_ppi": "HumanPPI",
    "ppi_affinity": "PPIAffinity",
    "yeast_ppi": "YeastPPI",
    "secondary": "secondary_structure",
})


def canonical_dataset_name(dataset_name: str) -> str:
    if dataset_name in DATASET_METRICS:
        return dataset_name
    resolved = ALIASES.get(dataset_name.strip().lower())
    if resolved is None:
        raise KeyError(
            f"Unknown dataset {dataset_name!r}. "
            f"Available={list(DATASET_METRICS)}"
        )
    return resolved


def get_reporting_metrics(dataset_name: str) -> tuple[str, str, str]:
    """Return the three headline metrics for a dataset."""

    return DATASET_METRICS[canonical_dataset_name(dataset_name)]


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch (including all CUDA devices)."""

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            try:
                torch.use_deterministic_algorithms(True, warn_only=True)
            except TypeError:
                torch.use_deterministic_algorithms(True)


# =============================================================================
# General conversion helpers
# =============================================================================

def to_numpy(value: Any, dtype: Any | None = None) -> np.ndarray:
    if value is None:
        raise ValueError("Cannot convert None to NumPy array.")
    if torch is not None and isinstance(value, torch.Tensor):
        array = value.detach().cpu().numpy()
    else:
        array = np.asarray(value)
    return array.astype(dtype, copy=False) if dtype is not None else array


def sigmoid(values: Any) -> np.ndarray:
    x = to_numpy(values, dtype=np.float64)
    positive = x >= 0
    result = np.empty_like(x, dtype=np.float64)
    result[positive] = 1.0 / (1.0 + np.exp(-x[positive]))
    exp_x = np.exp(x[~positive])
    result[~positive] = exp_x / (1.0 + exp_x)
    return result


def softmax(values: Any, axis: int = -1) -> np.ndarray:
    x = to_numpy(values, dtype=np.float64)
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def probabilities_from_output(output: Any, task_type: str) -> np.ndarray:
    """Convert model logits to probabilities when required."""

    values = to_numpy(output)
    if task_type in {"binary_classification", "residue_binary_classification"}:
        if values.ndim > 1 and values.shape[-1] == 2:
            return softmax(values, axis=-1)[..., 1]
        return sigmoid(np.squeeze(values, axis=-1) if values.ndim > 1 and values.shape[-1] == 1 else values)
    if task_type in {"multiclass_classification", "residue_multiclass_classification"}:
        return softmax(values, axis=-1)
    return values


def _safe_float(value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return result if math.isfinite(result) else float("nan")


def _safe_roc_auc(y_true: np.ndarray, y_prob: np.ndarray, **kwargs: Any) -> float:
    try:
        return float(roc_auc_score(y_true, y_prob, **kwargs))
    except (ValueError, TypeError):
        return float("nan")


def _safe_pr_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    try:
        return float(average_precision_score(y_true, y_prob))
    except (ValueError, TypeError):
        return float("nan")


# =============================================================================
# Validation threshold selection
# =============================================================================

def find_optimal_threshold(
    y_true: Any,
    y_prob: Any,
    method: str = "best_f1",
    thresholds: Sequence[float] | None = None,
) -> tuple[float, dict[str, float]]:
    """Select a binary threshold using validation predictions only.

    Supported methods: ``fixed_0.5``, ``best_f1``, ``best_mcc``, ``youden``.
    """

    true = to_numpy(y_true, dtype=np.int64).reshape(-1)
    prob = to_numpy(y_prob, dtype=np.float64).reshape(-1)
    valid = np.isfinite(prob)
    true, prob = true[valid], prob[valid]
    if len(true) == 0:
        raise ValueError("No valid samples for threshold selection.")
    if method == "fixed_0.5":
        chosen = 0.5
    else:
        candidates = np.asarray(
            thresholds if thresholds is not None else np.linspace(0.01, 0.99, 99),
            dtype=np.float64,
        )
        scores: list[float] = []
        for threshold in candidates:
            pred = (prob >= threshold).astype(np.int64)
            if method == "best_f1":
                score = f1_score(true, pred, zero_division=0)
            elif method == "best_mcc":
                score = matthews_corrcoef(true, pred) if len(np.unique(pred)) > 1 else -1.0
            elif method == "youden":
                matrix = confusion_matrix(true, pred, labels=[0, 1])
                tn, fp, fn, tp = matrix.ravel()
                sensitivity = tp / (tp + fn) if tp + fn else 0.0
                specificity = tn / (tn + fp) if tn + fp else 0.0
                score = sensitivity + specificity - 1.0
            else:
                raise ValueError(f"Unsupported threshold method: {method}")
            scores.append(float(score))
        # On ties, choose the threshold closest to 0.5 for stability.
        best_score = max(scores)
        tied = np.flatnonzero(np.isclose(scores, best_score, rtol=1e-12, atol=1e-12))
        best_index = tied[np.argmin(np.abs(candidates[tied] - 0.5))]
        chosen = float(candidates[best_index])
    pred = (prob >= chosen).astype(np.int64)
    diagnostics = {
        "threshold": chosen,
        "f1": float(f1_score(true, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(true, pred)) if len(np.unique(pred)) > 1 else 0.0,
        "method": method,
    }
    return chosen, diagnostics


# =============================================================================
# Prediction metrics
# =============================================================================

def regression_metrics(y_true: Any, y_pred: Any) -> dict[str, float]:
    true = to_numpy(y_true, dtype=np.float64).reshape(-1)
    pred = to_numpy(y_pred, dtype=np.float64).reshape(-1)
    valid = np.isfinite(true) & np.isfinite(pred)
    true, pred = true[valid], pred[valid]
    if len(true) == 0:
        raise ValueError("No valid regression samples.")
    spearman = stats.spearmanr(true, pred)
    pearson = stats.pearsonr(true, pred) if len(true) >= 2 else (float("nan"), float("nan"))
    return {
        "n": float(len(true)),
        "mae": float(mean_absolute_error(true, pred)),
        "rmse": float(np.sqrt(mean_squared_error(true, pred))),
        "r2": float(r2_score(true, pred)) if len(true) >= 2 else float("nan"),
        "spearman": _safe_float(spearman.statistic),
        "spearman_pvalue": _safe_float(spearman.pvalue),
        "pearson": _safe_float(pearson.statistic if hasattr(pearson, "statistic") else pearson[0]),
        "pearson_pvalue": _safe_float(pearson.pvalue if hasattr(pearson, "pvalue") else pearson[1]),
    }


def binary_metrics(y_true: Any, y_prob: Any, threshold: float) -> dict[str, float]:
    true = to_numpy(y_true, dtype=np.int64).reshape(-1)
    prob = to_numpy(y_prob, dtype=np.float64).reshape(-1)
    valid = np.isfinite(prob)
    true, prob = true[valid], prob[valid]
    pred = (prob >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(true, pred, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if tp + fn else float("nan")
    specificity = tn / (tn + fp) if tn + fp else float("nan")
    npv = tn / (tn + fn) if tn + fn else float("nan")
    return {
        "n": float(len(true)),
        "accuracy": float(accuracy_score(true, pred)),
        "f1": float(f1_score(true, pred, zero_division=0)),
        "precision": float(precision_score(true, pred, zero_division=0)),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "npv": float(npv),
        "mcc": float(matthews_corrcoef(true, pred)) if len(np.unique(pred)) > 1 else 0.0,
        "roc_auc": _safe_roc_auc(true, prob),
        "pr_auc": _safe_pr_auc(true, prob),
        "threshold": float(threshold),
        "tn": float(tn), "fp": float(fp), "fn": float(fn), "tp": float(tp),
    }


def multiclass_metrics(y_true: Any, y_prob: Any) -> dict[str, float]:
    true = to_numpy(y_true, dtype=np.int64).reshape(-1)
    prob = to_numpy(y_prob, dtype=np.float64)
    if prob.ndim != 2:
        raise ValueError(f"Multiclass probability must be [N,C], received {prob.shape}")
    pred = np.argmax(prob, axis=1)
    result = {
        "n": float(len(true)),
        "accuracy": float(accuracy_score(true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(true, pred)),
        "macro_f1": float(f1_score(true, pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(true, pred, average="weighted", zero_division=0)),
        "macro_precision": float(precision_score(true, pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(true, pred, average="macro", zero_division=0)),
    }
    result["macro_roc_auc"] = _safe_roc_auc(true, prob, multi_class="ovr", average="macro")
    return result


def _flatten_residue_arrays(
    y_true: Any,
    y_value: Any,
    valid_mask: Any | None,
) -> tuple[np.ndarray, np.ndarray]:
    true = to_numpy(y_true)
    value = to_numpy(y_value)
    if valid_mask is None:
        mask = np.ones(true.shape, dtype=bool)
    else:
        mask = to_numpy(valid_mask).astype(bool)
    if mask.shape != true.shape:
        raise ValueError(f"valid_mask shape {mask.shape} != y_true shape {true.shape}")
    if value.ndim == true.ndim + 1:
        return true[mask], value[mask, :]
    if value.shape != true.shape:
        raise ValueError(f"Prediction shape {value.shape} incompatible with labels {true.shape}")
    return true[mask], value[mask]


def residue_binary_metrics(
    y_true: Any,
    y_prob: Any,
    valid_mask: Any,
    threshold: float,
) -> dict[str, float]:
    true, prob = _flatten_residue_arrays(y_true, y_prob, valid_mask)
    true = true.astype(np.int64)
    prob = prob.astype(np.float64)
    pred = (prob >= threshold).astype(np.int64)
    return {
        "n_residues": float(len(true)),
        "accuracy": float(accuracy_score(true, pred)),
        "macro_f1": float(f1_score(true, pred, average="macro", zero_division=0)),
        "positive_f1": float(f1_score(true, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(true, pred)) if len(np.unique(pred)) > 1 else 0.0,
        "roc_auc": _safe_roc_auc(true, prob),
        "pr_auc": _safe_pr_auc(true, prob),
        "threshold": float(threshold),
    }


def residue_multiclass_metrics(y_true: Any, y_prob: Any, valid_mask: Any) -> dict[str, float]:
    true, prob = _flatten_residue_arrays(y_true, y_prob, valid_mask)
    true = true.astype(np.int64)
    pred = np.argmax(prob, axis=1)
    return {
        "n_residues": float(len(true)),
        "accuracy": float(accuracy_score(true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(true, pred)),
        "macro_f1": float(f1_score(true, pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(true, pred, average="weighted", zero_division=0)),
    }


def multioutput_regression_metrics(
    y_true: Any,
    y_pred: Any,
    target_names: Sequence[str] | None = None,
) -> dict[str, float]:
    true = to_numpy(y_true, dtype=np.float64)
    pred = to_numpy(y_pred, dtype=np.float64)
    if true.ndim != 2 or pred.shape != true.shape:
        raise ValueError(f"Multi-output arrays must match [N,T]; true={true.shape}, pred={pred.shape}")
    names = list(target_names or [f"target_{i}" for i in range(true.shape[1])])
    if len(names) != true.shape[1]:
        raise ValueError("target_names length does not match number of targets.")
    maes, rmses, r2s = [], [], []
    result: dict[str, float] = {"n": float(true.shape[0]), "n_targets": float(true.shape[1])}
    for index, name in enumerate(names):
        valid = np.isfinite(true[:, index]) & np.isfinite(pred[:, index])
        t, p = true[valid, index], pred[valid, index]
        mae = float(mean_absolute_error(t, p))
        rmse = float(np.sqrt(mean_squared_error(t, p)))
        r2 = float(r2_score(t, p)) if len(t) >= 2 else float("nan")
        result[f"{name}_mae"] = mae
        result[f"{name}_rmse"] = rmse
        result[f"{name}_r2"] = r2
        maes.append(mae); rmses.append(rmse); r2s.append(r2)
    result["mean_mae"] = float(np.nanmean(maes))
    result["mean_rmse"] = float(np.nanmean(rmses))
    result["mean_r2"] = float(np.nanmean(r2s))
    return result


def calculate_metrics(
    dataset_name: str,
    task_type: str,
    y_true: Any,
    y_pred: Any | None = None,
    y_prob: Any | None = None,
    threshold: float | None = None,
    valid_mask: Any | None = None,
    target_names: Sequence[str] | None = None,
    include_all: bool = False,
) -> dict[str, float]:
    """Calculate metrics and return exactly three by default.

    Pass ``include_all=True`` to retain additional diagnostics.
    """

    name = canonical_dataset_name(dataset_name)
    if task_type == "regression":
        metrics = regression_metrics(y_true, y_pred)
    elif task_type == "binary_classification":
        if threshold is None:
            raise ValueError("Binary evaluation requires a validation-selected threshold.")
        metrics = binary_metrics(y_true, y_prob, threshold)
    elif task_type == "multiclass_classification":
        metrics = multiclass_metrics(y_true, y_prob)
    elif task_type == "residue_binary_classification":
        if threshold is None:
            raise ValueError("Residue binary evaluation requires a threshold.")
        metrics = residue_binary_metrics(y_true, y_prob, valid_mask, threshold)
    elif task_type == "residue_multiclass_classification":
        metrics = residue_multiclass_metrics(y_true, y_prob, valid_mask)
    elif task_type == "multioutput_regression":
        metrics = multioutput_regression_metrics(y_true, y_pred, target_names)
    else:
        raise ValueError(f"Unsupported task_type: {task_type}")
    if include_all:
        metrics["reporting_metrics"] = list(get_reporting_metrics(name))  # type: ignore[assignment]
        return metrics
    selected = get_reporting_metrics(name)
    missing = [metric for metric in selected if metric not in metrics]
    if missing:
        raise KeyError(f"Metrics {missing} were not calculated for {name}/{task_type}")
    return {metric: float(metrics[metric]) for metric in selected}


# =============================================================================
# Prediction tables
# =============================================================================

def build_prediction_dataframe(
    task_type: str,
    sample_ids: Sequence[Any],
    y_true: Any,
    y_pred: Any | None = None,
    y_prob: Any | None = None,
    threshold: float | None = None,
    class_names: Sequence[str] | None = None,
    target_names: Sequence[str] | None = None,
) -> pd.DataFrame:
    ids = [str(value) for value in sample_ids]
    true = to_numpy(y_true)
    if len(ids) != len(true):
        raise ValueError(f"sample_ids={len(ids)} but y_true={len(true)}")
    if task_type == "regression":
        pred = to_numpy(y_pred, dtype=np.float64).reshape(-1)
        true_flat = true.astype(np.float64).reshape(-1)
        return pd.DataFrame({
            "sample_id": ids, "actual": true_flat, "predicted": pred,
            "error": pred - true_flat, "absolute_error": np.abs(pred - true_flat),
            "squared_error": np.square(pred - true_flat),
        })
    if task_type == "binary_classification":
        if threshold is None:
            raise ValueError("threshold is required")
        prob = to_numpy(y_prob, dtype=np.float64).reshape(-1)
        pred = (prob >= threshold).astype(int)
        true_flat = true.astype(int).reshape(-1)
        return pd.DataFrame({
            "sample_id": ids, "actual": true_flat, "predicted": pred,
            "probability": prob, "threshold": threshold, "correct": pred == true_flat,
        })
    if task_type == "multiclass_classification":
        prob = to_numpy(y_prob, dtype=np.float64)
        pred = np.argmax(prob, axis=1)
        true_flat = true.astype(int).reshape(-1)
        frame: dict[str, Any] = {
            "sample_id": ids, "actual": true_flat, "predicted": pred,
            "correct": pred == true_flat,
        }
        names = list(class_names or [str(i) for i in range(prob.shape[1])])
        for index, name in enumerate(names):
            frame[f"prob_{name}"] = prob[:, index]
        return pd.DataFrame(frame)
    if task_type == "multioutput_regression":
        pred = to_numpy(y_pred, dtype=np.float64)
        true_array = true.astype(np.float64)
        names = list(target_names or [f"target_{i}" for i in range(true_array.shape[1])])
        frame = {"sample_id": ids}
        for index, name in enumerate(names):
            frame[f"actual_{name}"] = true_array[:, index]
            frame[f"predicted_{name}"] = pred[:, index]
            frame[f"absolute_error_{name}"] = np.abs(pred[:, index] - true_array[:, index])
        return pd.DataFrame(frame)
    raise ValueError(
        "Use build_residue_prediction_dataframe for residue-level predictions; "
        f"received {task_type}."
    )


def build_residue_prediction_dataframe(
    sample_ids: Sequence[Any],
    sequences: Sequence[str],
    y_true: Any,
    y_prob: Any,
    valid_mask: Any,
    task_type: str,
    threshold: float | None = None,
) -> pd.DataFrame:
    true = to_numpy(y_true)
    prob = to_numpy(y_prob)
    mask = to_numpy(valid_mask).astype(bool)
    records: list[dict[str, Any]] = []
    for sample_index, sample_id in enumerate(sample_ids):
        valid_positions = np.flatnonzero(mask[sample_index])
        for position in valid_positions:
            record: dict[str, Any] = {
                "sample_id": str(sample_id), "position": int(position),
                "residue": sequences[sample_index][position],
                "actual": int(true[sample_index, position]),
            }
            if task_type == "residue_binary_classification":
                if threshold is None:
                    raise ValueError("threshold required")
                value = float(prob[sample_index, position])
                record.update(probability=value, predicted=int(value >= threshold), threshold=threshold)
            else:
                values = prob[sample_index, position]
                record["predicted"] = int(np.argmax(values))
                for class_index, value in enumerate(values):
                    record[f"prob_class_{class_index}"] = float(value)
            record["correct"] = record["predicted"] == record["actual"]
            records.append(record)
    return pd.DataFrame.from_records(records)


# =============================================================================
# Counterfactual faithfulness
# =============================================================================

def prediction_drop(
    task_type: str,
    original_output: Any,
    perturbed_output: Any,
    y_true: Any | None = None,
) -> np.ndarray:
    """Per-sample prediction change caused by a counterfactual.

    Classification uses the probability assigned to the original predicted
    class (or true class when y_true is supplied). Regression uses absolute
    output change.
    """

    original = to_numpy(original_output, dtype=np.float64)
    perturbed = to_numpy(perturbed_output, dtype=np.float64)
    if original.shape != perturbed.shape:
        raise ValueError(f"Output shapes differ: {original.shape} vs {perturbed.shape}")
    if task_type in {"regression", "multioutput_regression"}:
        difference = np.abs(original - perturbed)
        return np.mean(difference, axis=1) if difference.ndim > 1 else difference
    if task_type == "binary_classification":
        original_prob = original.reshape(-1)
        perturbed_prob = perturbed.reshape(-1)
        labels = (
            to_numpy(y_true, dtype=np.int64).reshape(-1)
            if y_true is not None
            else (original_prob >= 0.5).astype(np.int64)
        )
        original_class_prob = np.where(labels == 1, original_prob, 1.0 - original_prob)
        perturbed_class_prob = np.where(labels == 1, perturbed_prob, 1.0 - perturbed_prob)
        return original_class_prob - perturbed_class_prob
    if task_type == "multiclass_classification":
        labels = (
            to_numpy(y_true, dtype=np.int64).reshape(-1)
            if y_true is not None
            else np.argmax(original, axis=1)
        )
        row = np.arange(len(labels))
        return original[row, labels] - perturbed[row, labels]
    raise ValueError(f"Unsupported task for sample-level prediction drop: {task_type}")


def faithfulness_metrics(
    top_drop: Any,
    random_drop: Any,
    bottom_drop: Any,
    confidence: float = DEFAULT_CONFIDENCE,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    seed: int = 42,
) -> dict[str, Any]:
    top = to_numpy(top_drop, dtype=np.float64).reshape(-1)
    random_values = to_numpy(random_drop, dtype=np.float64)
    random_mean = np.mean(random_values, axis=1) if random_values.ndim > 1 else random_values.reshape(-1)
    bottom = to_numpy(bottom_drop, dtype=np.float64).reshape(-1)
    if not (len(top) == len(random_mean) == len(bottom)):
        raise ValueError("Faithfulness arrays must have equal sample counts.")
    top_random = top - random_mean
    top_bottom = top - bottom
    ci_random = bootstrap_confidence_interval(top_random, np.mean, confidence, n_bootstrap, seed)
    ci_bottom = bootstrap_confidence_interval(top_bottom, np.mean, confidence, n_bootstrap, seed + 1)
    return {
        "n": len(top),
        "top_drop_mean": float(np.mean(top)),
        "top_drop_sd": float(np.std(top, ddof=1)) if len(top) > 1 else 0.0,
        "random_drop_mean": float(np.mean(random_mean)),
        "random_drop_sd": float(np.std(random_mean, ddof=1)) if len(random_mean) > 1 else 0.0,
        "bottom_drop_mean": float(np.mean(bottom)),
        "bottom_drop_sd": float(np.std(bottom, ddof=1)) if len(bottom) > 1 else 0.0,
        "top_minus_random_mean": float(np.mean(top_random)),
        "top_minus_random_ci_lower": ci_random[0],
        "top_minus_random_ci_upper": ci_random[1],
        "top_minus_bottom_mean": float(np.mean(top_bottom)),
        "top_minus_bottom_ci_lower": ci_bottom[0],
        "top_minus_bottom_ci_upper": ci_bottom[1],
        "top_greater_random_ratio": float(np.mean(top > random_mean)),
        "top_greater_bottom_ratio": float(np.mean(top > bottom)),
        "top_vs_random": paired_statistical_test(top, random_mean),
        "top_vs_bottom": paired_statistical_test(top, bottom),
    }


def build_counterfactual_dataframe(
    sample_ids: Sequence[Any],
    top_drop: Any,
    random_drop: Any,
    bottom_drop: Any,
    selected_positions: Sequence[Any] | None = None,
    selected_residues: Sequence[Any] | None = None,
    replacement_residues: Sequence[Any] | None = None,
) -> pd.DataFrame:
    top = to_numpy(top_drop).reshape(-1)
    random_values = to_numpy(random_drop)
    random_mean = np.mean(random_values, axis=1) if random_values.ndim > 1 else random_values.reshape(-1)
    random_sd = np.std(random_values, axis=1, ddof=1) if random_values.ndim > 1 and random_values.shape[1] > 1 else np.zeros_like(random_mean)
    bottom = to_numpy(bottom_drop).reshape(-1)
    frame: dict[str, Any] = {
        "sample_id": [str(value) for value in sample_ids],
        "top_drop": top, "random_drop_mean": random_mean,
        "random_drop_sd": random_sd, "bottom_drop": bottom,
        "top_minus_random": top - random_mean, "top_minus_bottom": top - bottom,
    }
    for key, values in (
        ("selected_positions", selected_positions),
        ("selected_residues", selected_residues),
        ("replacement_residues", replacement_residues),
    ):
        if values is not None:
            frame[key] = [json.dumps(value, ensure_ascii=False) if isinstance(value, (list, tuple, dict, np.ndarray)) else value for value in values]
    return pd.DataFrame(frame)


# =============================================================================
# Statistics and confidence intervals
# =============================================================================

def bootstrap_confidence_interval(
    values: Any,
    statistic: Callable[[np.ndarray], float] = np.mean,
    confidence: float = DEFAULT_CONFIDENCE,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    seed: int = 42,
) -> tuple[float, float]:
    array = to_numpy(values, dtype=np.float64).reshape(-1)
    array = array[np.isfinite(array)]
    if len(array) == 0:
        return float("nan"), float("nan")
    if len(array) == 1:
        value = float(statistic(array))
        return value, value
    rng = np.random.default_rng(seed)
    estimates = np.empty(n_bootstrap, dtype=np.float64)
    for index in range(n_bootstrap):
        sample = rng.choice(array, size=len(array), replace=True)
        estimates[index] = statistic(sample)
    alpha = 1.0 - confidence
    return (
        float(np.quantile(estimates, alpha / 2.0)),
        float(np.quantile(estimates, 1.0 - alpha / 2.0)),
    )


def paired_statistical_test(first: Any, second: Any) -> dict[str, float | str]:
    a = to_numpy(first, dtype=np.float64).reshape(-1)
    b = to_numpy(second, dtype=np.float64).reshape(-1)
    valid = np.isfinite(a) & np.isfinite(b)
    a, b = a[valid], b[valid]
    difference = a - b
    if len(difference) == 0:
        return {"test": "wilcoxon", "n": 0.0, "statistic": float("nan"), "pvalue": float("nan")}
    if np.allclose(difference, 0.0):
        statistic, pvalue = 0.0, 1.0
    else:
        result = stats.wilcoxon(a, b, alternative="two-sided", zero_method="wilcox")
        statistic, pvalue = float(result.statistic), float(result.pvalue)
    sd = np.std(difference, ddof=1) if len(difference) > 1 else 0.0
    cohen_dz = float(np.mean(difference) / sd) if sd > 0 else 0.0
    positive = np.sum(difference > 0)
    negative = np.sum(difference < 0)
    rank_biserial = float((positive - negative) / (positive + negative)) if positive + negative else 0.0
    return {
        "test": "wilcoxon_signed_rank", "n": float(len(difference)),
        "statistic": statistic, "pvalue": pvalue,
        "mean_difference": float(np.mean(difference)),
        "median_difference": float(np.median(difference)),
        "cohen_dz": cohen_dz, "rank_biserial": rank_biserial,
    }


def summarize_seed_results(
    seed_metrics: Sequence[Mapping[str, Any]],
    dataset_name: str,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    confidence: float = DEFAULT_CONFIDENCE,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Aggregate the three headline metrics across independent seeds.

    With only three seeds, the CI uses the Student-t distribution and is
    necessarily wide. Both SD and CI are retained.
    """

    if len(seed_metrics) != len(seeds):
        raise ValueError(f"metrics={len(seed_metrics)} but seeds={len(seeds)}")
    headline = get_reporting_metrics(dataset_name)
    rows = []
    for seed, metrics in zip(seeds, seed_metrics):
        row = {"seed": int(seed)}
        for metric in headline:
            if metric not in metrics:
                raise KeyError(f"Seed {seed} lacks metric {metric!r}")
            row[metric] = float(metrics[metric])
        rows.append(row)
    seed_frame = pd.DataFrame(rows)
    summary: dict[str, Any] = {
        "dataset": canonical_dataset_name(dataset_name),
        "seeds": [int(seed) for seed in seeds],
        "n_seeds": len(seeds),
        "confidence_level": confidence,
        "metrics": {},
    }
    alpha = 1.0 - confidence
    for metric in headline:
        values = seed_frame[metric].to_numpy(dtype=float)
        mean = float(np.mean(values))
        sd = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        if len(values) > 1:
            sem = sd / math.sqrt(len(values))
            critical = float(stats.t.ppf(1.0 - alpha / 2.0, df=len(values) - 1))
            lower, upper = mean - critical * sem, mean + critical * sem
        else:
            lower = upper = mean
        summary["metrics"][metric] = {
            "mean": mean, "sd": sd, "ci_lower": float(lower), "ci_upper": float(upper),
            "formatted": f"{mean:.4f} ± {sd:.4f} (95% CI {lower:.4f}–{upper:.4f})",
        }
    return seed_frame, summary


def summarize_seed_metric_files(
    metric_files: Sequence[str | Path],
    dataset_name: str,
    seeds: Sequence[int] = DEFAULT_SEEDS,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    metrics = []
    for path in metric_files:
        metrics.append(json.loads(Path(path).read_text(encoding="utf-8")))
    return summarize_seed_results(metrics, dataset_name, seeds)


# =============================================================================
# Runtime and memory monitoring
# =============================================================================

class ResourceMonitor(AbstractContextManager["ResourceMonitor"]):
    """Measure elapsed time, process RAM, and peak CUDA memory.

    Example::

        with ResourceMonitor("test") as monitor:
            run_inference()
        stats = monitor.summary(n_samples=100, n_residues=25000)
    """

    def __init__(self, stage: str, gpu_ids: Sequence[int] | None = None, sample_interval: float = 0.1):
        self.stage = stage
        self.gpu_ids = list(gpu_ids) if gpu_ids is not None else None
        self.sample_interval = sample_interval
        self.process = psutil.Process(os.getpid()) if psutil is not None else None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.start_time = 0.0
        self.elapsed_seconds = 0.0
        self.cpu_rss_start = 0
        self.cpu_rss_end = 0
        self.cpu_rss_peak = 0
        self.gpu_stats: list[dict[str, float | int | str]] = []

    def _sample_cpu(self) -> None:
        if self.process is None:
            return
        while not self._stop_event.wait(self.sample_interval):
            try:
                self.cpu_rss_peak = max(self.cpu_rss_peak, self.process.memory_info().rss)
            except Exception:
                break

    def __enter__(self) -> "ResourceMonitor":
        self.cpu_rss_start = self.process.memory_info().rss if self.process is not None else 0
        self.cpu_rss_peak = self.cpu_rss_start
        if torch is not None and torch.cuda.is_available():
            ids = self.gpu_ids if self.gpu_ids is not None else list(range(torch.cuda.device_count()))
            self.gpu_ids = ids
            for gpu_id in ids:
                torch.cuda.reset_peak_memory_stats(gpu_id)
            torch.cuda.synchronize()
        self.start_time = time.perf_counter()
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._sample_cpu, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        if torch is not None and torch.cuda.is_available():
            torch.cuda.synchronize()
        self.elapsed_seconds = time.perf_counter() - self.start_time
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self.sample_interval * 3))
        self.cpu_rss_end = self.process.memory_info().rss if self.process is not None else 0
        self.cpu_rss_peak = max(self.cpu_rss_peak, self.cpu_rss_end)
        self.gpu_stats = []
        if torch is not None and torch.cuda.is_available():
            for gpu_id in self.gpu_ids or []:
                properties = torch.cuda.get_device_properties(gpu_id)
                allocated = torch.cuda.max_memory_allocated(gpu_id)
                reserved = torch.cuda.max_memory_reserved(gpu_id)
                total = properties.total_memory
                self.gpu_stats.append({
                    "gpu_id": gpu_id, "gpu_name": properties.name,
                    "peak_allocated_gb": allocated / 1024**3,
                    "peak_reserved_gb": reserved / 1024**3,
                    "total_memory_gb": total / 1024**3,
                    "peak_allocated_percent": allocated / total * 100.0,
                    "peak_reserved_percent": reserved / total * 100.0,
                })
        return None

    def summary(self, n_samples: int | None = None, n_residues: int | None = None) -> dict[str, Any]:
        result: dict[str, Any] = {
            "stage": self.stage,
            "elapsed_seconds": float(self.elapsed_seconds),
            "elapsed_minutes": float(self.elapsed_seconds / 60.0),
            "cpu_rss_start_gb": self.cpu_rss_start / 1024**3,
            "cpu_rss_end_gb": self.cpu_rss_end / 1024**3,
            "cpu_rss_peak_gb": self.cpu_rss_peak / 1024**3,
            "cpu_memory_monitor_available": psutil is not None,
            "gpu": self.gpu_stats,
        }
        if n_samples is not None and self.elapsed_seconds > 0:
            result["n_samples"] = int(n_samples)
            result["samples_per_second"] = float(n_samples / self.elapsed_seconds)
            result["milliseconds_per_sample"] = float(self.elapsed_seconds / n_samples * 1000.0) if n_samples else float("nan")
        if n_residues is not None and self.elapsed_seconds > 0:
            result["n_residues"] = int(n_residues)
            result["residues_per_second"] = float(n_residues / self.elapsed_seconds)
        return result


# =============================================================================
# Saving
# =============================================================================

def make_json_serializable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): make_json_serializable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [make_json_serializable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if torch is not None and isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def save_json(data: Any, output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(make_json_serializable(data), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return path


def save_dataframe(dataframe: pd.DataFrame, output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    dataframe.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def save_predictions(dataframe: pd.DataFrame, output_path: str | Path) -> Path:
    return save_dataframe(dataframe, output_path)


def save_training_history(history: Sequence[Mapping[str, Any]], output_path: str | Path) -> Path:
    return save_dataframe(pd.DataFrame([make_json_serializable(row) for row in history]), output_path)


def append_summary_csv(row: Mapping[str, Any], output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame([make_json_serializable(row)])
    frame.to_csv(path, mode="a", header=not path.exists(), index=False, encoding="utf-8-sig")
    return path


def save_seed_summary(
    seed_frame: pd.DataFrame,
    summary: Mapping[str, Any],
    output_dir: str | Path,
) -> dict[str, Path]:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    return {
        "seed_metrics": save_dataframe(seed_frame, directory / "seed_metrics.csv"),
        "seed_summary": save_json(summary, directory / "seed_summary.json"),
    }


# =============================================================================
# Self-test
# =============================================================================

def _self_test(output_dir: Path) -> None:
    print("[SELF-TEST] evaluation.py")
    set_seed(42)
    y_true = np.array([0, 1, 0, 1, 1, 0])
    y_prob = np.array([0.10, 0.80, 0.30, 0.65, 0.90, 0.20])
    threshold, threshold_info = find_optimal_threshold(y_true, y_prob, "best_f1")
    metrics = calculate_metrics(
        "BinarySubcellular", "binary_classification", y_true,
        y_prob=y_prob, threshold=threshold, include_all=True,
    )
    predictions = build_prediction_dataframe(
        "binary_classification", [f"sample_{i}" for i in range(len(y_true))],
        y_true, y_prob=y_prob, threshold=threshold,
    )
    rng = np.random.default_rng(42)
    top = rng.normal(0.25, 0.05, size=30)
    random_values = rng.normal(0.10, 0.04, size=(30, 50))
    bottom = rng.normal(0.03, 0.02, size=30)
    faithfulness = faithfulness_metrics(top, random_values, bottom, n_bootstrap=200)
    with ResourceMonitor("self_test") as monitor:
        time.sleep(0.05)
    resources = monitor.summary(n_samples=len(y_true), n_residues=100)
    save_json(threshold_info, output_dir / "threshold.json")
    save_json(metrics, output_dir / "metrics.json")
    save_predictions(predictions, output_dir / "predictions.csv")
    save_json(faithfulness, output_dir / "faithfulness.json")
    save_json(resources, output_dir / "resources.json")
    print(json.dumps(make_json_serializable(metrics), indent=2))
    print(f"[DONE] Self-test outputs: {output_dir.resolve()}")


def main() -> int:
    parser = argparse.ArgumentParser(description="CF-RationalePLM evaluation utility self-test.")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("evaluation_self_test"))
    parser.add_argument("--list-metrics", action="store_true")
    args = parser.parse_args()
    if args.list_metrics:
        for dataset, metrics in DATASET_METRICS.items():
            print(f"{dataset:<24}: {', '.join(metrics)}")
    if args.self_test:
        _self_test(args.output_dir)
    if not args.list_metrics and not args.self_test:
        parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
