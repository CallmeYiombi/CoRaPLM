#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Independent test and counterfactual-faithfulness evaluation for CF-RationalePLM.

This script is compatible with ``input.py``, ``evaluation.py`` and
``train_val.py``. It never tunes a threshold on the test set: binary thresholds
are loaded from each validation-selected ``best_model.pt`` checkpoint.

Default evaluation:
    * every registered dataset for seeds 42, 43 and 44;
    * original test performance using exactly three headline metrics;
    * top-rationale, random and bottom-rationale counterfactual substitutions;
    * 10 independent random controls per test sample;
    * paired Wilcoxon tests and bootstrap 95% confidence intervals;
    * prediction/rationale CSV, metrics JSON, and resource-use JSON files.

Example smoke test::

    CUDA_VISIBLE_DEVICES=3 python test.py --datasets Solubility --seeds 42 \
        --max-test-samples 64 --random-repeats 2

Full test::

    CUDA_VISIBLE_DEVICES=3 python test.py
"""

from __future__ import annotations

import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "3")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# See the matching note in train_val.py: DPLM's remote code needs Python 3.11's
# datetime.UTC, which is only an alias for timezone.utc. No-op on 3.11+.
import datetime as _datetime
if not hasattr(_datetime, "UTC"):
    _datetime.UTC = _datetime.timezone.utc

import argparse
import json
import math
import sys
import traceback
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoTokenizer

from benchmark_reporting import benchmark_row, save_benchmark_table
from input import DATASET_CONFIGS, DatasetConfig, get_dataset_config, load_dataset_split, resolve_dataset_name
from evaluation import (
    DEFAULT_SEEDS,
    ResourceMonitor,
    build_counterfactual_dataframe,
    build_prediction_dataframe,
    calculate_metrics,
    faithfulness_metrics,
    get_reporting_metrics,
    prediction_drop,
    save_dataframe,
    save_json,
    save_predictions,
    save_seed_summary,
    set_seed,
    summarize_seed_results,
)
from train_val import (
    CFRationalePLM,
    IGNORE_INDEX,
    SequenceCollator,
    SequenceTaskDataset,
    move_batch,
)
from cfr_eval_ext import (
    ResidueCollector, extended_residue_metrics, rationale_epitope_overlap,
    positive_drops, summarize_positive_faithfulness,
)
from cfr_mask_curve import (
    MaskCurveRunner, summarize_mask_curve, tolerant_epitope_overlap, save_records_npz,
)

CFR_MASK_CURVE = os.environ.get("CFR_MASK_CURVE", "0") == "1"
CFR_MASK_RATIOS = tuple(float(x) for x in
    os.environ.get("CFR_MASK_RATIOS", "0.05,0.10,0.20,0.30").split(","))
CFR_MASK_REPEATS = int(os.environ.get("CFR_MASK_REPEATS", "2"))
CFR_EPITOPE_TOL = tuple(int(x) for x in
    os.environ.get("CFR_EPITOPE_TOL", "0,1,2").split(","))


def load_checkpoint(path: Path, device: torch.device) -> dict[str, Any]:
    """Load a trusted training checkpoint across recent PyTorch versions."""
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")
    required = {
        "model_state_dict", "dataset_name", "backbone_name", "output_dim",
        "target_mean", "target_std", "model_hparams", "seed",
    }
    missing = sorted(required.difference(checkpoint))
    if missing:
        raise KeyError(f"Checkpoint {path} is missing keys: {missing}")
    return checkpoint


def build_model(
    checkpoint: Mapping[str, Any],
    config: DatasetConfig,
    device: torch.device,
) -> tuple[Any, CFRationalePLM]:
    backbone = str(checkpoint["backbone_name"])
    tokenizer = AutoTokenizer.from_pretrained(backbone, trust_remote_code=True)
    hparams = dict(checkpoint["model_hparams"])
    model = CFRationalePLM(
        backbone_name=backbone,
        tokenizer=tokenizer,
        config=config,
        output_dim=int(checkpoint["output_dim"]),
        target_mean=np.asarray(checkpoint["target_mean"], dtype=np.float32),
        target_std=np.asarray(checkpoint["target_std"], dtype=np.float32),
        selector_dim=int(hparams.get("selector_dim", 128)),
        dropout=float(hparams.get("dropout", 0.1)),
        selection_ratio=float(hparams.get("selection_ratio", 0.10)),
        plm_weight=float(hparams.get("plm_weight", 1.0)),
        blosum_weight=float(hparams.get("blosum_weight", 0.5)),
        # Checkpoints without this key predate 2026-12-14 and were trained without
        # biopython, i.e. on the identity scores. Keep evaluating them that way.
        blosum_source=str(hparams.get("blosum_source", "identity")),
        temperature=float(hparams.get("temperature", 1.0)),
        plm_substitution_mode=str(hparams.get("plm_substitution_mode", "masked")),
        local_adapter=bool(hparams.get("local_adapter", False)),
        hybrid_pool=bool(hparams.get("hybrid_pool", False)),
        adapter_dim=int(hparams.get("adapter_dim", 128)),
        layer_mix=bool(hparams.get("layer_mix", False)),
        rank_loss_weight=float(hparams.get("rank_loss_weight", 0.0)),
        scale_weighted_loss=bool(hparams.get("scale_weighted_loss", False)),
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device).eval()
    return tokenizer, model


def make_test_loader(
    config: DatasetConfig,
    tokenizer: Any,
    data_root: Path,
    batch_size: int,
    num_workers: int,
    max_residues: int,
    chunk_overlap: int,
    max_test_samples: int | None,
) -> tuple[DataLoader, SequenceTaskDataset]:
    frame, _ = load_dataset_split(config.name, "test", data_root, parse=True, validate=True)
    if max_test_samples is not None:
        n_samples = min(int(max_test_samples), len(frame))
        if n_samples <= 0:
            raise ValueError(f"max_test_samples must be positive; received {max_test_samples}")
        # Debug-only subsampling must not take the first N rows because several
        # benchmark CSV files are ordered by class. Preserve class proportions
        # for sequence-level classification and use reproducible random sampling
        # for the remaining task types.
        if config.task_type in {"binary_classification", "multiclass_classification"}:
            counts = frame["target"].value_counts()
            can_stratify = (
                len(counts) >= 2
                and int(counts.min()) >= 2
                and n_samples >= len(counts)
                and n_samples < len(frame)
            )
            if can_stratify:
                frame, _ = train_test_split(
                    frame,
                    train_size=n_samples,
                    random_state=42,
                    stratify=frame["target"],
                )
            else:
                frame = frame.sample(n=n_samples, random_state=42)
        else:
            frame = frame.sample(n=n_samples, random_state=42)
        frame = frame.reset_index(drop=True)
        print(f"[INFO    ] [{config.name}/test] debug sample selected: {len(frame):,} rows")
        if config.task_type in {"binary_classification", "multiclass_classification"}:
            print(f"[INFO    ] [{config.name}/test] sampled class counts: {frame['target'].value_counts().sort_index().to_dict()}")
    dataset = SequenceTaskDataset(frame, config, max_residues, chunk_overlap)
    collator = SequenceCollator(tokenizer, config, max_residues)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        collate_fn=collator,
        pin_memory=True,
    )
    return loader, dataset


def output_for_evaluation(model: CFRationalePLM, prediction: torch.Tensor) -> torch.Tensor:
    """Return probabilities for classification and physical units for regression."""
    # NumPy cannot consume BFloat16 tensors. Convert once here so every original
    # and counterfactual output follows the same safe FP32 evaluation path.
    output = model.denormalize_prediction(prediction).float()
    if model.task_type == "binary_classification":
        return torch.sigmoid(output).float()
    if model.task_type in {"multiclass_classification", "residue_binary_classification", "residue_multiclass_classification"}:
        return torch.softmax(output, dim=-1).float()
    return output.float()


def residue_sample_drop(
    original_probability: torch.Tensor,
    perturbed_probability: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
) -> np.ndarray:
    """Mean true-class probability drop per sequence/chunk for residue tasks."""
    rows: list[float] = []
    for index in range(targets.shape[0]):
        valid = valid_mask[index] & targets[index].ne(IGNORE_INDEX)
        if not bool(valid.any()):
            rows.append(float("nan"))
            continue
        labels = targets[index, valid].long()
        original = original_probability[index, valid].gather(1, labels[:, None]).squeeze(1)
        perturbed = perturbed_probability[index, valid].gather(1, labels[:, None]).squeeze(1)
        rows.append(float((original - perturbed).mean().detach().cpu()))
    return np.asarray(rows, dtype=np.float64)


def batch_drop(
    config: DatasetConfig,
    original_output: torch.Tensor,
    perturbed_output: torch.Tensor,
    batch: Mapping[str, Any],
) -> np.ndarray:
    if config.task_type.startswith("residue_"):
        return residue_sample_drop(
            original_output, perturbed_output, batch["targets"], batch["valid_mask"],
        )
    return prediction_drop(
        config.task_type,
        original_output.detach().float().cpu().numpy(),
        perturbed_output.detach().float().cpu().numpy(),
        y_true=batch["targets"].detach().cpu().numpy()
        if "classification" in config.task_type else None,
    )


def rationale_details(
    original: Mapping[str, Any],
    top_cf: Mapping[str, Any],
    tokenizer: Any,
    sample_ids: Sequence[str],
) -> tuple[list[Any], list[Any], list[dict[str, Any]]]:
    """Extract selected token positions, residues and scores for auditability."""
    batch_positions: list[Any] = []
    batch_residues: list[Any] = []
    long_rows: list[dict[str, Any]] = []
    n_branches = len(original["branches"])
    for row_index, sample_id in enumerate(sample_ids):
        sample_positions: dict[str, list[int]] = {}
        sample_residues: dict[str, list[str]] = {}
        for branch_index in range(n_branches):
            branch_name = "sequence" if n_branches == 1 else ("sequence_a" if branch_index == 0 else "sequence_b")
            branch = original["branches"][branch_index]
            selected = top_cf["selection_masks"][branch_index][row_index].detach().gt(0.5)
            token_positions = (
                torch.nonzero(selected, as_tuple=True)[0]
                .detach().cpu().tolist()
            )
            residue_positions = [max(0, int(position) - 1) for position in token_positions]
            token_ids = branch["input_ids"][row_index, token_positions].detach().cpu().tolist()
            residues = tokenizer.convert_ids_to_tokens(token_ids)
            scores = branch["scores"][row_index, token_positions].detach().cpu().float().tolist()
            sample_positions[branch_name] = residue_positions
            sample_residues[branch_name] = [str(value) for value in residues]
            for position, residue, score in zip(residue_positions, residues, scores):
                long_rows.append({
                    "sample_id": str(sample_id), "branch": branch_name,
                    "position_0based": int(position), "position_1based": int(position) + 1,
                    "residue": str(residue), "rationale_score": float(score),
                })
        if n_branches == 1:
            batch_positions.append(sample_positions["sequence"])
            batch_residues.append(sample_residues["sequence"])
        else:
            batch_positions.append(sample_positions)
            batch_residues.append(sample_residues)
    return batch_positions, batch_residues, long_rows


def add_residue_prediction_rows(
    records: list[dict[str, Any]],
    raw_batch: Mapping[str, Any],
    targets: torch.Tensor,
    probability: torch.Tensor,
    valid_mask: torch.Tensor,
    task_type: str,
    threshold: float | None,
) -> None:
    """Save one row per valid residue, with sequence positions excluding BOS."""
    targets_np = targets.detach().cpu().numpy()
    probability_np = probability.detach().cpu().float().numpy()
    valid_np = (valid_mask & targets.ne(IGNORE_INDEX)).detach().cpu().numpy().astype(bool)
    sequences = raw_batch["sequences"]
    for row_index, sample_id in enumerate(raw_batch["sample_ids"]):
        for token_position in np.flatnonzero(valid_np[row_index]):
            sequence_position = int(token_position) - 1
            if not (0 <= sequence_position < len(sequences[row_index])):
                continue
            actual = int(targets_np[row_index, token_position])
            values = probability_np[row_index, token_position]
            row: dict[str, Any] = {
                "sample_id": str(sample_id),
                "position_0based": sequence_position,
                "position_1based": sequence_position + 1,
                "residue": sequences[row_index][sequence_position],
                "actual": actual,
            }
            if task_type == "residue_binary_classification":
                if threshold is None:
                    raise ValueError("Validation threshold is missing for residue binary task.")
                positive_probability = float(values[1])
                row.update(
                    probability=positive_probability,
                    predicted=int(positive_probability >= threshold),
                    threshold=float(threshold),
                )
            else:
                row["predicted"] = int(np.argmax(values))
                for class_index, value in enumerate(values):
                    row[f"prob_class_{class_index}"] = float(value)
            row["correct"] = bool(row["predicted"] == actual)
            records.append(row)


def summarize_numeric_rows(rows: Sequence[Mapping[str, Any]], seeds: Sequence[int]) -> dict[str, Any]:
    """Student-t mean/SD/95% CI summary for numeric faithfulness results."""
    frame = pd.DataFrame(rows)
    summary: dict[str, Any] = {"seeds": [int(seed) for seed in seeds], "n_seeds": len(rows), "metrics": {}}
    excluded = {"seed", "n"}
    for column in frame.columns:
        if column in excluded or not pd.api.types.is_numeric_dtype(frame[column]):
            continue
        values = frame[column].to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        if len(values) == 0:
            continue
        mean = float(np.mean(values))
        sd = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        if len(values) > 1:
            critical = float(stats.t.ppf(0.975, df=len(values) - 1))
            half_width = critical * sd / math.sqrt(len(values))
        else:
            half_width = 0.0
        summary["metrics"][column] = {
            "mean": mean, "sd": sd,
            "ci_lower": mean - half_width, "ci_upper": mean + half_width,
            "formatted": f"{mean:.4f} ± {sd:.4f} (95% CI {mean-half_width:.4f}–{mean+half_width:.4f})",
        }
    return summary


@torch.inference_mode()
def evaluate_seed(
    config: DatasetConfig,
    checkpoint_path: Path,
    run_dir: Path,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any]]:
    checkpoint = load_checkpoint(checkpoint_path, device)
    if resolve_dataset_name(str(checkpoint["dataset_name"])) != config.name:
        raise ValueError(f"Checkpoint dataset={checkpoint['dataset_name']} but requested={config.name}")
    seed = int(checkpoint["seed"])
    set_seed(seed)
    if args.eval_blosum_weight is not None:
        checkpoint["model_hparams"] = {**checkpoint["model_hparams"], "blosum_weight": args.eval_blosum_weight}
    tokenizer, model = build_model(checkpoint, config, device)
    loader, dataset = make_test_loader(
        config, tokenizer, args.data_root, args.batch_size, args.num_workers,
        args.max_residues, args.chunk_overlap, args.max_test_samples,
    )
    threshold = checkpoint.get("threshold")
    if config.task_type in {"binary_classification", "residue_binary_classification"} and threshold is None:
        raise ValueError("Binary checkpoint has no validation-selected threshold; test threshold tuning is forbidden.")
    threshold = float(threshold) if threshold is not None else None

    sample_ids: list[str] = []
    actual_parts: list[np.ndarray] = []
    output_parts: list[np.ndarray] = []
    residue_actual: list[np.ndarray] = []
    residue_probability: list[np.ndarray] = []
    prediction_rows: list[dict[str, Any]] = []
    top_drop_parts: list[np.ndarray] = []
    bottom_drop_parts: list[np.ndarray] = []
    random_drop_parts: list[np.ndarray] = []
    selected_positions: list[Any] = []
    selected_residues: list[Any] = []
    rationale_rows: list[dict[str, Any]] = []
    collector = ResidueCollector()
    epitope_overlap = None
    top_pos_parts: list = []
    bottom_pos_parts: list = []
    random_pos_parts: list = []
    is_residue_binary = config.task_type == "residue_binary_classification"
    mask_curve = None
    tolerant_overlap = None
    curve_runner = (MaskCurveRunner(ratios=CFR_MASK_RATIOS,
                                    random_repeats=CFR_MASK_REPEATS)
                    if (is_residue_binary and CFR_MASK_CURVE) else None)

    with ResourceMonitor(stage="independent_test", gpu_ids=[0]) as monitor:
        for raw_batch in tqdm(loader, desc=f"test:{config.name}:seed{seed}", leave=False):
            batch = move_batch(raw_batch, device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp and device.type == "cuda"):
                original = model(batch)
                original_output = output_for_evaluation(model, original["prediction"])
                top_cf = model.counterfactual(original, mode="top", differentiable=False)
                bottom_cf = model.counterfactual(original, mode="bottom", differentiable=False)
                top_output = output_for_evaluation(model, top_cf["prediction"])
                bottom_output = output_for_evaluation(model, bottom_cf["prediction"])

            top_drop_parts.append(batch_drop(config, original_output, top_output, batch))
            bottom_drop_parts.append(batch_drop(config, original_output, bottom_output, batch))
            if is_residue_binary:
                top_pos_parts.append(positive_drops(
                    original_output, top_output, batch["targets"], batch["valid_mask"]))
                bottom_pos_parts.append(positive_drops(
                    original_output, bottom_output, batch["targets"], batch["valid_mask"]))
            random_repeats: list[np.ndarray] = []
            random_pos_batch: list = []
            for repeat in range(args.random_repeats):
                # A deterministic but distinct control for every seed/batch/repeat.
                torch.manual_seed(seed * 100_003 + len(sample_ids) * 101 + repeat)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed * 100_003 + len(sample_ids) * 101 + repeat)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp and device.type == "cuda"):
                    random_cf = model.counterfactual(original, mode="random", differentiable=False)
                    random_output = output_for_evaluation(model, random_cf["prediction"])
                random_repeats.append(batch_drop(config, original_output, random_output, batch))
                if is_residue_binary:
                    random_pos_batch.append(positive_drops(
                        original_output, random_output, batch["targets"], batch["valid_mask"]))
            random_drop_parts.append(np.stack(random_repeats, axis=1))
            if is_residue_binary:
                random_pos_parts.append(random_pos_batch)

            positions, residues, long_rows = rationale_details(
                original, top_cf, tokenizer, raw_batch["sample_ids"],
            )
            selected_positions.extend(positions)
            selected_residues.extend(residues)
            rationale_rows.extend(long_rows)
            sample_ids.extend([str(value) for value in raw_batch["sample_ids"]])

            if config.task_type.startswith("residue_"):
                valid = batch["valid_mask"] & batch["targets"].ne(IGNORE_INDEX)
                residue_actual.append(batch["targets"][valid].detach().cpu().numpy())
                residue_probability.append(original_output[valid].detach().cpu().float().numpy())
                collector.add(raw_batch, batch["targets"], original_output, valid,
                              scores=original["branches"][0]["scores"])
                if curve_runner is not None:
                    curve_runner.run_batch(
                        model, original, raw_batch, batch, valid,
                        to_probability=lambda p: output_for_evaluation(model, p),
                        seed=seed,
                        autocast=lambda: torch.autocast(
                            "cuda", dtype=torch.bfloat16,
                            enabled=args.amp and device.type == "cuda"),
                    )
                add_residue_prediction_rows(
                    prediction_rows, raw_batch, batch["targets"], original_output,
                    batch["valid_mask"], config.task_type, threshold,
                )
            else:
                actual_parts.append(batch["targets"].detach().cpu().numpy())
                output_parts.append(original_output.detach().cpu().float().numpy())
    resources = monitor.summary(n_samples=len(dataset))

    if config.task_type.startswith("residue_"):
        actual = np.concatenate(residue_actual, axis=0)
        probability = np.concatenate(residue_probability, axis=0)
        if config.task_type == "residue_binary_classification":
            metrics = calculate_metrics(
                config.name, config.task_type, actual[None, :],
                y_prob=probability[:, 1][None, :], threshold=threshold,
                valid_mask=np.ones((1, len(actual)), dtype=bool), include_all=True,
            )
        else:
            metrics = calculate_metrics(
                config.name, config.task_type, actual[None, :],
                y_prob=probability[None, :, :],
                valid_mask=np.ones((1, len(actual)), dtype=bool), include_all=True,
            )
        prediction_frame = pd.DataFrame(prediction_rows)
        if config.task_type == "residue_binary_classification":
            run_dir.mkdir(parents=True, exist_ok=True)
            ext_records = collector.finalize()
            metrics.update(extended_residue_metrics(
                ext_records, threshold, n_boot=args.n_bootstrap, seed=seed))
            epitope_overlap = rationale_epitope_overlap(
                ext_records, selection_ratio=model.selection_ratio, seed=seed)
            save_records_npz(ext_records, run_dir / "residue_records.npz")
            tolerant_overlap = tolerant_epitope_overlap(
                ext_records, selection_ratio=model.selection_ratio,
                tolerances=CFR_EPITOPE_TOL, seed=seed)
            if curve_runner is not None:
                mask_curve = summarize_mask_curve(
                    curve_runner, ext_records, n_boot=args.n_bootstrap, seed=seed)
    else:
        actual = np.concatenate([np.atleast_1d(value) for value in actual_parts], axis=0)
        output = np.concatenate([np.atleast_1d(value) for value in output_parts], axis=0)
        target_names = checkpoint.get("target_names")
        if config.task_type == "binary_classification":
            metrics = calculate_metrics(config.name, config.task_type, actual, y_prob=output, threshold=threshold, include_all=True)
            prediction_frame = build_prediction_dataframe(config.task_type, sample_ids, actual, y_prob=output, threshold=threshold)
        elif config.task_type == "multiclass_classification":
            metrics = calculate_metrics(config.name, config.task_type, actual, y_prob=output, include_all=True)
            prediction_frame = build_prediction_dataframe(config.task_type, sample_ids, actual, y_prob=output)
        else:
            metrics = calculate_metrics(config.name, config.task_type, actual, y_pred=output, target_names=target_names, include_all=True)
            prediction_frame = build_prediction_dataframe(config.task_type, sample_ids, actual, y_pred=output, target_names=target_names)

    top_drop = np.concatenate(top_drop_parts)
    bottom_drop = np.concatenate(bottom_drop_parts)
    random_drop = np.concatenate(random_drop_parts, axis=0)
    finite = np.isfinite(top_drop) & np.isfinite(bottom_drop) & np.all(np.isfinite(random_drop), axis=1)
    faith = faithfulness_metrics(
        top_drop[finite], random_drop[finite], bottom_drop[finite],
        confidence=0.95, n_bootstrap=args.n_bootstrap, seed=seed,
    )
    faith["random_repeats"] = int(args.random_repeats)
    faith["selection_ratio"] = float(model.selection_ratio)
    faith["drop_definition"] = (
        "mean true-class probability drop per sequence/chunk"
        if config.task_type.startswith("residue_") else
        "true-class probability drop" if "classification" in config.task_type else
        "absolute prediction change"
    )
    faith["interpretation"] = "A faithful rationale should have top > random and top > bottom with positive CI and small paired-test p-values."

    counterfactual_frame = build_counterfactual_dataframe(
        np.asarray(sample_ids)[finite], top_drop[finite], random_drop[finite], bottom_drop[finite],
        selected_positions=np.asarray(selected_positions, dtype=object)[finite].tolist(),
        selected_residues=np.asarray(selected_residues, dtype=object)[finite].tolist(),
    )
    metrics["validation_threshold"] = threshold
    metrics["checkpoint_best_epoch"] = int(checkpoint.get("best_epoch", -1))
    metrics["seed"] = seed
    metrics["n_test_samples"] = len(dataset)

    run_dir.mkdir(parents=True, exist_ok=True)
    table_row = benchmark_row(config.name, metrics, seed=seed, stage="test")
    table_row["selection_metric"] = checkpoint.get("selection_metric", checkpoint.get("dataset_config", {}).get("primary_metric", "unknown"))
    table_row["selection_metadata_note"] = "Checkpoint metadata may predate metric fixes; inspect original training history for old checkpoints."
    metrics["benchmark_table"] = table_row
    save_json(metrics, run_dir / "test_metrics.json")
    save_benchmark_table([table_row], run_dir / "benchmark_table.csv")
    save_predictions(prediction_frame, run_dir / "test_predictions.csv")
    save_json(faith, run_dir / "faithfulness.json")
    if epitope_overlap is not None:
        save_json(epitope_overlap, run_dir / "rationale_epitope_overlap.json")
    if is_residue_binary and top_pos_parts:
        save_json(summarize_positive_faithfulness(
            top_pos_parts, random_pos_parts, bottom_pos_parts,
            n_bootstrap=args.n_bootstrap, seed=seed),
            run_dir / "faithfulness_positive.json")
    if tolerant_overlap is not None:
        save_json(tolerant_overlap, run_dir / "epitope_overlap_tolerant.json")
    if mask_curve is not None:
        save_json(mask_curve, run_dir / "mask_performance_curve.json")
    save_dataframe(counterfactual_frame, run_dir / "counterfactual_samples.csv")
    save_dataframe(pd.DataFrame(rationale_rows), run_dir / "rationale_positions.csv")
    save_json(resources, run_dir / "test_resource_usage.json")
    save_json({
        "checkpoint": str(checkpoint_path), "dataset": config.name, "seed": seed,
        "threshold_source": "validation checkpoint", "test_threshold_optimized": False,
        "reporting_metrics": list(get_reporting_metrics(config.name)),
        "random_repeats": args.random_repeats, "n_bootstrap": args.n_bootstrap,
        "blosum_weight": model.blosum_weight, "blosum_source": model.blosum_source,
    }, run_dir / "test_config.json")
    return metrics, faith


def parse_datasets(value: str) -> list[str]:
    if value.strip().lower() == "all":
        return list(DATASET_CONFIGS)
    return [resolve_dataset_name(item.strip()) for item in value.split(",") if item.strip()]


def flatten_faithfulness(seed: int, faith: Mapping[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {"seed": int(seed), "n": faith.get("n")}
    for key, value in faith.items():
        if isinstance(value, (int, float)) and key not in {"n", "random_repeats"}:
            row[key] = value
    for comparison in ("top_vs_random", "top_vs_bottom"):
        details = faith.get(comparison, {})
        if isinstance(details, Mapping):
            for key, value in details.items():
                if isinstance(value, (int, float)):
                    row[f"{comparison}_{key}"] = value
    return row


def run_all(args: argparse.Namespace) -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. test.py expects physical GPU 3.")
    device = torch.device("cuda:0")
    print(f"Physical CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")
    print(f"Logical device={device}, GPU={torch.cuda.get_device_name(0)}")
    print(f"Datasets={args.datasets} | Seeds={args.seeds}")
    failures: list[dict[str, Any]] = []
    benchmark_rows: list[dict[str, Any]] = []

    for dataset_name in args.datasets:
        config = get_dataset_config(dataset_name)
        dataset_root = args.output_dir / config.name / "cf_rationale"
        metric_rows: list[dict[str, Any]] = []
        faith_rows: list[dict[str, Any]] = []
        completed_seeds: list[int] = []
        for seed in args.seeds:
            checkpoint_path = dataset_root / f"seed_{seed}" / "best_model.pt"
            test_dir = dataset_root / f"seed_{seed}" / "test"
            if not checkpoint_path.is_file():
                message = f"Checkpoint not found: {checkpoint_path}"
                print(f"[SKIP] {message}")
                failures.append({"dataset": config.name, "seed": seed, "error": message})
                if args.require_all_checkpoints:
                    raise FileNotFoundError(message)
                continue
            try:
                print("\n" + "=" * 110)
                print(f"TEST DATASET={config.name} | SEED={seed} | CHECKPOINT={checkpoint_path}")
                print("=" * 110)
                metrics, faith = evaluate_seed(config, checkpoint_path, test_dir, args, device)
                metric_rows.append(metrics)
                benchmark_rows.append(metrics["benchmark_table"])
                faith_rows.append(flatten_faithfulness(seed, faith))
                completed_seeds.append(seed)
                headline = ", ".join(f"{name}={metrics[name]:.5f}" for name in get_reporting_metrics(config.name))
                print(f"[DONE] {headline} | top-random={faith['top_minus_random_mean']:.6f} | p={faith['top_vs_random']['pvalue']:.4g}")
            except Exception as exc:
                failure = {
                    "dataset": config.name, "seed": seed,
                    "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc(),
                }
                failures.append(failure)
                test_dir.mkdir(parents=True, exist_ok=True)
                save_json(failure, test_dir / "test_failure.json")
                print(f"[ERROR] {config.name}, seed={seed}: {exc}", file=sys.stderr)
                if not args.continue_on_error:
                    raise
                torch.cuda.empty_cache()

        if metric_rows:
            save_dataframe(pd.DataFrame(metric_rows), dataset_root / "test_seed_metrics_all.csv")
            save_benchmark_table([m["benchmark_table"] for m in metric_rows], dataset_root / "benchmark_table.csv")
        if faith_rows:
            faith_frame = pd.DataFrame(faith_rows)
            save_dataframe(faith_frame, dataset_root / "faithfulness_seed_metrics.csv")
            save_json(summarize_numeric_rows(faith_rows, completed_seeds), dataset_root / "faithfulness_seed_summary.json")
        if len(metric_rows) == len(args.seeds):
            seed_frame, summary = summarize_seed_results(metric_rows, config.name, completed_seeds)
            save_seed_summary(seed_frame, summary, dataset_root / "test_summary")
        elif metric_rows:
            save_json({
                "warning": "Partial seed results; a complete three-seed CI was not claimed.",
                "completed_seeds": completed_seeds,
            }, dataset_root / "partial_test_warning.json")

    if benchmark_rows:
        save_benchmark_table(benchmark_rows, args.output_dir / "benchmark_test_table.csv")
    save_json(failures, args.output_dir / "test_failures.json")
    print(f"\nTesting completed. failures_or_missing={len(failures)}")
    return 1 if failures and args.fail_on_missing_or_error else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Independent test and faithfulness evaluation for CF-RationalePLM.")
    parser.add_argument("--datasets", default="all", help="Comma-separated names; default evaluates all registered datasets.")
    parser.add_argument("--data-root", type=Path, default=(Path(__file__).resolve().parent / "../final_dataset").resolve())
    parser.add_argument("--output-dir", type=Path, default=Path("outputs_improved"), help="Same output root used by train_val.py.")
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-residues", type=int, default=1022)
    parser.add_argument("--chunk-overlap", type=int, default=128)
    parser.add_argument("--random-repeats", type=int, default=10, help="Independent random controls per test sample.")
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--eval-blosum-weight", type=float, default=None,
                        help="Override the checkpoint's BLOSUM weight for the test-time substitutions only. "
                             "0 perturbs every model with the same PLM-only substitutions.")
    parser.add_argument("--max-test-samples", type=int, default=None, help="Debug/smoke-test option only.")
    parser.add_argument("--no-amp", dest="amp", action="store_false", help="Disable BF16 autocast.")
    parser.set_defaults(amp=True)
    parser.add_argument("--require-all-checkpoints", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true", default=True)
    parser.add_argument("--stop-on-error", dest="continue_on_error", action="store_false")
    parser.add_argument("--fail-on-missing-or-error", action="store_true")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    args.datasets = parse_datasets(args.datasets)
    args.seeds = [int(value.strip()) for value in str(args.seeds).split(",") if value.strip()]
    args.data_root = args.data_root.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    if not args.data_root.is_dir():
        parser.error(f"Data root not found: {args.data_root}")
    if args.random_repeats < 2:
        parser.error("--random-repeats must be at least 2 to estimate random-control variability.")
    if args.n_bootstrap < 100:
        parser.error("--n-bootstrap must be at least 100.")
    if len(args.seeds) != 3:
        print(f"[WARNING] Study protocol specifies three seeds; received {args.seeds}.")
    return run_all(args)


if __name__ == "__main__":
    raise SystemExit(main())
