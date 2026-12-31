#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DeepProtein dataset registry, loader, optional parser, and inspector.

Examples
--------
List registered datasets::

    python 0_input.py --list

Inspect one dataset without parsing::

    python 0_input.py --dataset BinarySubcellular

Load, validate, parse, and print detailed statistics::

    python 0_input.py --dataset Betalactamase --parse --stats --show-sample

Inspect every registered dataset::

    python 0_input.py --dataset all --parse --stats

The default root is ``../final_dataset`` relative to this file. Override it
with ``--data-root`` or the ``DEEPPROTEIN_DATA_ROOT`` environment variable.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import numpy as np
import pandas as pd


PROTEIN_ALPHABET = set("ACDEFGHIKLMNPQRSTVWYXUBZOJ")
DNA_ALPHABET = set("ACGTN")
SPLITS = ("train", "valid", "test")


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    folder: str
    files: Mapping[str, str]
    input_type: str
    task_type: str
    sequence_columns: tuple[str, ...]
    target_columns: tuple[str, ...]
    parser: str = "identity"
    target_dtype: str = "float32"
    primary_metric: str = ""
    maximize_metric: bool = True
    num_classes: int | None = None
    id_column: str | None = None
    description: str = ""
    extra: Mapping[str, Any] = field(default_factory=dict)


DATASET_CONFIGS: dict[str, DatasetConfig] = {
    "Betalactamase": DatasetConfig(
        name="Betalactamase", folder="Betalactamase",
        files={"train": "train_Beta_lactamase_data.csv", "valid": "valid_Beta_lactamase_data.csv", "test": "test_Beta_lactamase_data.csv"},
        input_type="single_protein", task_type="regression",
        sequence_columns=("primary",), target_columns=("scaled_effect1",),
        parser="single_protein_scalar", primary_metric="spearman",
        description="Beta-lactamase mutation-effect regression.",
    ),
    "BinarySubcellular": DatasetConfig(
        name="BinarySubcellular", folder="BinarySubcellular",
        files={"train": "train_BinarySubcellular_data.csv", "valid": "valid_BinarySubcellular_data.csv", "test": "test_BinarySubcellular_data.csv"},
        input_type="single_protein", task_type="binary_classification",
        sequence_columns=("Protein_Sequence",), target_columns=("Localization_Label",),
        parser="single_protein_class", target_dtype="int64", num_classes=2,
        primary_metric="pr_auc", description="Binary subcellular-localization classification.",
    ),
    "Crispr": DatasetConfig(
        name="Crispr", folder="Crispr",
        files={"train": "Leenay_train.csv", "valid": "Leenay_valid.csv", "test": "Leenay_test.csv"},
        input_type="single_dna", task_type="regression",
        sequence_columns=("GuideSeq",), target_columns=("Label",),
        parser="single_dna_scalar", primary_metric="mae", maximize_metric=False,
        description="CRISPR guide-sequence repair-outcome regression.",
    ),
    "Fold": DatasetConfig(
        name="Fold", folder="Fold",
        files={"train": "homology_train.csv", "valid": "homology_valid.csv", "test": "homology_test.csv"},
        input_type="single_protein", task_type="multiclass_classification",
        sequence_columns=("sequence",), target_columns=("fold_label",),
        parser="single_protein_class", target_dtype="int64", primary_metric="accuracy",
        description="Homology-aware protein fold classification. The empty lowercase fold folder is ignored.",
    ),
    "HumanPPI": DatasetConfig(
        name="HumanPPI", folder="HumanPPI",
        files={"train": "train_HumanPPI_data.csv", "valid": "valid_HumanPPI_data.csv", "test": "test_HumanPPI_data.csv"},
        input_type="protein_pair", task_type="binary_classification",
        sequence_columns=("primary_1", "primary_2"), target_columns=("Interaction",),
        parser="protein_pair_class", target_dtype="int64", num_classes=2,
        primary_metric="pr_auc", description="Human protein-protein interaction classification.",
    ),
    "IEDB": DatasetConfig(
        name="IEDB", folder="IEDB",
        files={"train": "train_IEDB_data.csv", "valid": "valid_IEDB_data.csv", "test": "test_IEDB_data.csv"},
        input_type="single_protein", task_type="residue_binary_classification",
        sequence_columns=("X",), target_columns=("Y",), id_column="ID",
        parser="residue_indices", target_dtype="int64", num_classes=2,
        primary_metric="roc_auc", description="IEDB epitope residue prediction; Y stores positive residue indices.",
    ),
    "PDB": DatasetConfig(
        name="PDB", folder="PDB",
        files={"train": "train_PDB_data.csv", "valid": "valid_PDB_data.csv", "test": "test_PDB_data.csv"},
        input_type="single_protein", task_type="residue_binary_classification",
        sequence_columns=("X",), target_columns=("Y",), id_column="ID",
        parser="residue_indices", target_dtype="int64", num_classes=2,
        primary_metric="roc_auc", description="PDB-Jespersen epitope residue prediction.",
    ),
    "PPIAffinity": DatasetConfig(
        name="PPIAffinity", folder="PPIAffinity",
        files={"train": "train_PPIAffinity_data.csv", "valid": "valid_PPIAffinity_data.csv", "test": "test_PPIAffinity_data.csv"},
        input_type="protein_pair", task_type="regression",
        sequence_columns=("primary_1", "primary_2"), target_columns=("Interaction",),
        parser="protein_pair_scalar", primary_metric="r2",
        description="Protein-pair binding-affinity regression.",
    ),
    "Solubility": DatasetConfig(
        name="Solubility", folder="Solubility",
        files={"train": "train_Solubility_data.csv", "valid": "valid_Solubility_data.csv", "test": "test_Solubility_data.csv"},
        input_type="single_protein", task_type="binary_classification",
        sequence_columns=("primary",), target_columns=("solubility",),
        parser="single_protein_class", target_dtype="int64", num_classes=2,
        primary_metric="pr_auc", description="Protein solubility classification.",
    ),
    "Stability": DatasetConfig(
        name="Stability", folder="Stability",
        files={"train": "train_Stability_data.csv", "valid": "valid_Stability_data.csv", "test": "test_Stability_data.csv"},
        input_type="single_protein", task_type="regression",
        sequence_columns=("primary",), target_columns=("stability_score",),
        parser="single_protein_list_scalar", primary_metric="spearman",
        description="Protein stability regression; label is stored as a one-element list string.",
    ),
    "YeastPPI": DatasetConfig(
        name="YeastPPI", folder="YeastPPI",
        files={"train": "train_YeastPPI_data.csv", "valid": "valid_YeastPPI_data.csv", "test": "test_YeastPPI_data.csv"},
        input_type="protein_pair", task_type="binary_classification",
        sequence_columns=("primary_1", "primary_2"), target_columns=("Interaction",),
        parser="protein_pair_class", target_dtype="int64", num_classes=2,
        primary_metric="pr_auc", description="Yeast protein-protein interaction classification.",
    ),
    "chen": DatasetConfig(
        name="chen", folder="chen",
        files={"train": "chen_train.csv", "valid": "chen_val.csv", "test": "chen_test.csv"},
        input_type="antibody_pair", task_type="regression",
        sequence_columns=("X",), target_columns=("Y",), id_column="ID",
        parser="antibody_pair_scalar", primary_metric="mae", maximize_metric=False,
        description="SAbDab-Chen antibody heavy/light-chain property prediction.",
    ),
    "fluorescence": DatasetConfig(
        name="fluorescence", folder="fluorescence",
        files={"train": "train_fluorescence_data.csv", "valid": "valid_fluorescence_data.csv", "test": "test_fluorescence_data.csv"},
        input_type="single_protein", task_type="regression",
        sequence_columns=("Protein_Sequence",), target_columns=("log_Fluorescence",),
        parser="single_protein_scalar", primary_metric="spearman",
        description="Protein fluorescence regression.",
    ),
    "liberis": DatasetConfig(
        name="liberis", folder="liberis",
        files={"train": "train_liberis_data.csv", "valid": "valid_liberis_data.csv", "test": "test_liberis_data.csv"},
        input_type="single_protein", task_type="residue_binary_classification",
        sequence_columns=("X",), target_columns=("Y",), id_column="ID",
        parser="residue_indices", target_dtype="int64", num_classes=2,
        primary_metric="roc_auc", description="SAbDab-Liberis paratope residue prediction.",
    ),
    "secondary_structure": DatasetConfig(
        name="secondary_structure", folder="secondary_structure",
        files={"train": "secondary_structure_train.csv", "valid": "secondary_structure_valid.csv", "test": "secondary_structure_test.csv"},
        input_type="single_protein", task_type="residue_multiclass_classification",
        sequence_columns=("sequence",), target_columns=("ss3_label",),
        parser="secondary_structure", target_dtype="int64", num_classes=3,
        primary_metric="accuracy", description="Three-state residue-level secondary-structure prediction.",
        extra={"valid_mask_column": "valid_mask"},
    ),
    "subcellular": DatasetConfig(
        name="subcellular", folder="subcellular",
        files={"train": "train_subcellular_data.csv", "valid": "valid_subcellular_data.csv", "test": "test_subcellular_data.csv"},
        input_type="single_protein", task_type="multiclass_classification",
        sequence_columns=("Protein_Sequence",), target_columns=("Localization_Label",),
        parser="single_protein_class", target_dtype="int64", primary_metric="accuracy",
        description="Multiclass subcellular-localization prediction.",
    ),
    "tap": DatasetConfig(
        name="tap", folder="tap",
        files={"train": "tap_train.csv", "valid": "tap_val.csv", "test": "tap_test.csv"},
        input_type="antibody_pair", task_type="multioutput_regression",
        sequence_columns=("X",), target_columns=("CDR_Length", "PSH", "PPC", "PNC", "SFvCSP"), id_column="ID",
        parser="antibody_pair_multioutput", primary_metric="mean_mae", maximize_metric=False,
        description="TAP antibody heavy/light-chain multi-output developability prediction.",
    ),
}


ALIASES = {
    "beta": "Betalactamase", "betalactamase": "Betalactamase",
    "binarysubcellular": "BinarySubcellular", "binary_subcellular": "BinarySubcellular",
    "crispr": "Crispr", "fold": "Fold", "humanppi": "HumanPPI",
    "human_ppi": "HumanPPI", "iedb": "IEDB", "pdb": "PDB",
    "ppiaffinity": "PPIAffinity", "ppi_affinity": "PPIAffinity",
    "solubility": "Solubility", "stability": "Stability",
    "yeastppi": "YeastPPI", "yeast_ppi": "YeastPPI", "chen": "chen",
    "fluorescence": "fluorescence", "liberis": "liberis",
    "secondary_structure": "secondary_structure", "secondary": "secondary_structure",
    "subcellular": "subcellular", "tap": "tap",
}


def log(message: str, status: str = "INFO") -> None:
    print(f"[{status:<8}] {message}", flush=True)


def resolve_dataset_name(name: str) -> str:
    if name in DATASET_CONFIGS:
        return name
    resolved = ALIASES.get(name.strip().lower())
    if resolved:
        return resolved
    choices = ", ".join(DATASET_CONFIGS)
    raise KeyError(f"Unknown dataset '{name}'. Available datasets: {choices}")


def get_dataset_config(name: str) -> DatasetConfig:
    return DATASET_CONFIGS[resolve_dataset_name(name)]


def default_data_root() -> Path:
    env_root = os.environ.get("DEEPPROTEIN_DATA_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    return (Path(__file__).resolve().parent / "../final_dataset").resolve()


def get_file_path(config: DatasetConfig, split: str, data_root: str | Path | None = None) -> Path:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}; received {split!r}")
    root = Path(data_root).expanduser().resolve() if data_root else default_data_root()
    return root / config.folder / config.files[split]


def _required_columns(config: DatasetConfig) -> list[str]:
    columns = list(config.sequence_columns) + list(config.target_columns)
    if config.id_column:
        columns.append(config.id_column)
    valid_mask_column = config.extra.get("valid_mask_column")
    if valid_mask_column:
        columns.append(str(valid_mask_column))
    return list(dict.fromkeys(columns))


def load_raw_split(name: str, split: str, data_root: str | Path | None = None) -> pd.DataFrame:
    config = get_dataset_config(name)
    path = get_file_path(config, split, data_root)
    log(f"[{config.name}/{split}] path checked: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"Required CSV not found: {path}")
    start = time.perf_counter()
    # dtype=str prevents pandas overflow for very long residue-label strings.
    df = pd.read_csv(path, dtype=str, low_memory=False)
    elapsed = time.perf_counter() - start
    log(f"[{config.name}/{split}] data loaded: {len(df):,} rows, {len(df.columns)} columns, {elapsed:.3f}s", "DONE")
    return df


def validate_dataframe(df: pd.DataFrame, config: DatasetConfig, split: str) -> dict[str, Any]:
    required = _required_columns(config)
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"[{config.name}/{split}] missing columns: {missing}; found={list(df.columns)}")
    null_counts = df[required].isna().sum().to_dict()
    empty_counts = {
        column: int(df[column].fillna("").astype(str).str.strip().eq("").sum())
        for column in required
    }
    result = {
        "rows": len(df), "columns": list(df.columns), "missing_columns": missing,
        "null_counts": {k: int(v) for k, v in null_counts.items()}, "empty_counts": empty_counts,
    }
    problems = sum(null_counts.values()) + sum(empty_counts.values())
    status = "WARN" if problems else "DONE"
    log(f"[{config.name}/{split}] required columns validated: null={sum(null_counts.values())}, empty={sum(empty_counts.values())}", status)
    return result


def clean_sequence(value: Any, alphabet: str = "protein") -> str:
    text = "" if value is None else str(value).upper()
    allowed = PROTEIN_ALPHABET if alphabet == "protein" else DNA_ALPHABET
    return "".join(character for character in text if character in allowed)


def parse_scalar(value: Any) -> float:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return float("nan")
    text = str(value).strip()
    try:
        parsed = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        parsed = text
    if isinstance(parsed, (list, tuple, np.ndarray)):
        if len(parsed) != 1:
            raise ValueError(f"Expected one scalar but received {parsed!r}")
        parsed = parsed[0]
    return float(parsed)


def parse_int_list(value: Any) -> list[int]:
    if isinstance(value, (list, tuple, np.ndarray)):
        return [int(item) for item in value]
    text = str(value).strip()
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, (list, tuple, np.ndarray)):
            return [int(item) for item in parsed]
    except (ValueError, SyntaxError):
        pass
    return [int(token) for token in re.findall(r"-?\d+", text)]


def parse_antibody_pair(value: Any) -> tuple[str, str]:
    if isinstance(value, (list, tuple)):
        items = list(value)
    else:
        text = str(value).strip()
        try:
            parsed = ast.literal_eval(text)
            items = list(parsed) if isinstance(parsed, (list, tuple)) else [parsed]
        except (ValueError, SyntaxError):
            # Fallback for strings containing nested quotes and trailing commas.
            items = re.findall(r"[ACDEFGHIKLMNPQRSTVWYXUBZOJ]{20,}", text.upper())
    cleaned = [clean_sequence(str(item), "protein") for item in items]
    cleaned = [item for item in cleaned if item]
    if len(cleaned) != 2:
        raise ValueError(f"Expected antibody heavy/light pair, found {len(cleaned)} sequences")
    return cleaned[0], cleaned[1]


def parse_secondary_labels(value: Any) -> list[int]:
    text = str(value).strip()
    return [int(character) for character in text if character in "012"]


def parse_valid_mask(value: Any, expected_length: int) -> list[int]:
    text = str(value).strip().replace(".0", "")
    mask = [int(character) for character in text if character in "01"]
    if len(mask) != expected_length:
        raise ValueError(f"valid_mask length={len(mask)} differs from sequence={expected_length}; refusing invented labels")
    return mask


def _sample_id(row_index: Any, row: pd.Series, config: DatasetConfig, split: str) -> str:
    if config.id_column and config.id_column in row and pd.notna(row[config.id_column]):
        return str(row[config.id_column])
    return f"{config.name}_{split}_{row_index}"


def parse_dataframe(df: pd.DataFrame, config: DatasetConfig, split: str) -> pd.DataFrame:
    log(f"[{config.name}/{split}] parser started: {config.parser}")
    records: list[dict[str, Any]] = []
    failures: list[str] = []
    for row_index, row in df.iterrows():
        try:
            record: dict[str, Any] = {"sample_id": _sample_id(row_index, row, config, split)}
            parser = config.parser
            if parser.startswith("single_protein"):
                record["sequence"] = clean_sequence(row[config.sequence_columns[0]], "protein")
                if parser.endswith("class"):
                    record["target"] = int(float(row[config.target_columns[0]]))
                else:
                    record["target"] = parse_scalar(row[config.target_columns[0]])
            elif parser == "single_dna_scalar":
                record["sequence"] = clean_sequence(row[config.sequence_columns[0]], "dna")
                record["target"] = parse_scalar(row[config.target_columns[0]])
            elif parser.startswith("protein_pair"):
                record["sequence_a"] = clean_sequence(row[config.sequence_columns[0]], "protein")
                record["sequence_b"] = clean_sequence(row[config.sequence_columns[1]], "protein")
                record["target"] = int(float(row[config.target_columns[0]])) if parser.endswith("class") else parse_scalar(row[config.target_columns[0]])
            elif parser.startswith("antibody_pair"):
                record["sequence_a"], record["sequence_b"] = parse_antibody_pair(row[config.sequence_columns[0]])
                if parser.endswith("multioutput"):
                    record["target"] = [parse_scalar(row[column]) for column in config.target_columns]
                else:
                    record["target"] = parse_scalar(row[config.target_columns[0]])
            elif parser == "residue_indices":
                sequence = clean_sequence(row[config.sequence_columns[0]], "protein")
                raw_sequence = str(row[config.sequence_columns[0]]).strip().upper()
                if sequence != raw_sequence:
                    raise ValueError("Cleaning would change annotated residue coordinates")
                positive_indices = parse_int_list(row[config.target_columns[0]])
                if any(index < 0 or index >= len(sequence) for index in positive_indices):
                    raise ValueError(f"Residue index outside sequence length {len(sequence)}: {positive_indices[:10]}")
                labels = np.zeros(len(sequence), dtype=np.int64)
                labels[positive_indices] = 1
                record.update(sequence=sequence, target=labels.tolist(), positive_indices=positive_indices)
            elif parser == "secondary_structure":
                sequence = clean_sequence(row[config.sequence_columns[0]], "protein")
                labels = parse_secondary_labels(row[config.target_columns[0]])
                if len(labels) != len(sequence):
                    raise ValueError(f"sequence length={len(sequence)} but ss3 length={len(labels)}")
                mask_column = str(config.extra["valid_mask_column"])
                record.update(sequence=sequence, target=labels, valid_mask=parse_valid_mask(row[mask_column], len(sequence)))
            else:
                raise ValueError(f"Unsupported parser: {parser}")
            records.append(record)
        except Exception as exc:  # report several failures together
            failures.append(f"row={row_index}: {type(exc).__name__}: {exc}")
            if len(failures) >= 20:
                break
    if failures:
        preview = "\n  ".join(failures[:10])
        raise ValueError(f"[{config.name}/{split}] parsing failed ({len(failures)} shown/encountered):\n  {preview}")
    parsed = pd.DataFrame.from_records(records)
    log(f"[{config.name}/{split}] parsed: {len(parsed):,} samples, columns={list(parsed.columns)}", "DONE")
    return parsed


def load_dataset_split(
    name: str,
    split: str,
    data_root: str | Path | None = None,
    parse: bool = False,
    validate: bool = True,
) -> tuple[pd.DataFrame, DatasetConfig]:
    config = get_dataset_config(name)
    df = load_raw_split(config.name, split, data_root)
    if validate:
        validate_dataframe(df, config, split)
    if parse:
        df = parse_dataframe(df, config, split)
    return df, config


def _sequence_series(df: pd.DataFrame, config: DatasetConfig, parsed: bool) -> list[pd.Series]:
    if parsed:
        columns = [column for column in ("sequence", "sequence_a", "sequence_b") if column in df.columns]
    else:
        columns = list(config.sequence_columns)
        if config.input_type == "antibody_pair":
            return []
    return [df[column].fillna("").astype(str) for column in columns]


def summarize_dataframe(df: pd.DataFrame, config: DatasetConfig, split: str, parsed: bool) -> dict[str, Any]:
    result: dict[str, Any] = {"dataset": config.name, "split": split, "rows": len(df), "parsed": parsed}
    sequence_stats = []
    for series in _sequence_series(df, config, parsed):
        lengths = series.str.len().to_numpy()
        if len(lengths):
            sequence_stats.append({
                "min": int(np.min(lengths)), "median": float(np.median(lengths)),
                "mean": float(np.mean(lengths)), "max": int(np.max(lengths)),
            })
    result["sequence_length"] = sequence_stats
    if parsed and "target" in df.columns:
        targets = df["target"]
        if config.task_type in {"binary_classification", "multiclass_classification"}:
            result["class_counts"] = {str(k): int(v) for k, v in Counter(targets.tolist()).items()}
        elif config.task_type == "regression":
            values = pd.to_numeric(targets, errors="coerce").to_numpy(dtype=float)
            result["target"] = {
                "min": float(np.nanmin(values)), "mean": float(np.nanmean(values)),
                "std": float(np.nanstd(values)), "max": float(np.nanmax(values)),
            }
        elif config.task_type.startswith("residue_"):
            flat = [label for labels in targets for label in labels]
            result["residue_class_counts"] = {str(k): int(v) for k, v in Counter(flat).items()}
    return result


def print_config(config: DatasetConfig, data_root: Path) -> None:
    print("\n" + "=" * 100)
    print(f"DATASET: {config.name}")
    print("=" * 100)
    print(f"Description       : {config.description}")
    print(f"Folder            : {data_root / config.folder}")
    print(f"Input type        : {config.input_type}")
    print(f"Task type         : {config.task_type}")
    print(f"Sequence columns  : {list(config.sequence_columns)}")
    print(f"Target columns    : {list(config.target_columns)}")
    print(f"Target dtype      : {config.target_dtype}")
    print(f"Parser            : {config.parser}")
    print(f"Number of classes : {config.num_classes if config.num_classes is not None else 'infer/NA'}")
    print(f"Primary metric    : {config.primary_metric} ({'maximize' if config.maximize_metric else 'minimize'})")
    for split in SPLITS:
        path = get_file_path(config, split, data_root)
        print(f"{split.capitalize():<18}: {path.name} [{'FOUND' if path.is_file() else 'MISSING'}]")


def print_sample(df: pd.DataFrame, parsed: bool) -> None:
    if df.empty:
        print("Sample: <empty dataframe>")
        return
    row = df.iloc[0].to_dict()
    print("Sample:")
    for key, value in row.items():
        if isinstance(value, list) and len(value) > 30:
            display = f"{value[:20]} ... (length={len(value)})"
        else:
            display = str(value)
            if len(display) > 300:
                display = display[:300] + f"... (characters={len(str(value))})"
        print(f"  {key}: {display}")
    if parsed:
        for key in ("sequence", "sequence_a", "sequence_b"):
            if key in row:
                print(f"  {key}_length: {len(row[key])}")


def inspect_dataset(
    name: str,
    data_root: Path,
    splits: Iterable[str],
    parse: bool,
    stats: bool,
    show_sample: bool,
    max_rows: int | None,
) -> dict[str, Any]:
    config = get_dataset_config(name)
    print_config(config, data_root)
    report: dict[str, Any] = {"config": config.__dict__, "splits": {}}
    for split in splits:
        try:
            raw_df = load_raw_split(config.name, split, data_root)
            if max_rows is not None:
                raw_df = raw_df.head(max_rows).copy()
                log(f"[{config.name}/{split}] --max-rows applied: {len(raw_df):,} rows", "INFO")
            validation = validate_dataframe(raw_df, config, split)
            df = parse_dataframe(raw_df, config, split) if parse else raw_df
            summary = summarize_dataframe(df, config, split, parsed=parse) if stats else {"rows": len(df)}
            report["splits"][split] = {"status": "success", "validation": validation, "summary": summary}
            if stats:
                print("Statistics:")
                print(json.dumps(summary, ensure_ascii=False, indent=2))
            if show_sample:
                print_sample(df, parsed=parse)
        except Exception as exc:
            log(f"[{config.name}/{split}] failed: {type(exc).__name__}: {exc}", "ERROR")
            report["splits"][split] = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
    return report


def print_registry() -> None:
    print(f"Registered datasets: {len(DATASET_CONFIGS)}")
    print("-" * 120)
    print(f"{'Dataset':<22} {'Input':<20} {'Task':<36} {'Parser'}")
    print("-" * 120)
    for config in DATASET_CONFIGS.values():
        print(f"{config.name:<22} {config.input_type:<20} {config.task_type:<36} {config.parser}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Load, validate, optionally parse, and inspect DeepProtein datasets.")
    parser.add_argument("--dataset", default=None, help="Dataset name, alias, comma-separated names, or 'all'.")
    parser.add_argument("--data-root", type=Path, default=default_data_root(), help="Root containing the dataset folders (default: ../final_dataset).")
    parser.add_argument("--split", choices=("train", "valid", "test", "all"), default="all")
    parser.add_argument("--parse", action="store_true", help="Apply the configured parser and emit model-ready common columns.")
    parser.add_argument("--stats", action="store_true", help="Print sequence/target statistics (most useful with --parse).")
    parser.add_argument("--show-sample", action="store_true", help="Print the first raw or parsed sample.")
    parser.add_argument("--max-rows", type=int, default=None, help="Inspect only the first N rows; useful for parser smoke tests.")
    parser.add_argument("--list", action="store_true", help="List the registry and exit unless --dataset is also provided.")
    parser.add_argument("--save-report", type=Path, default=None, help="Optional JSON path for the inspection report.")
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()
    data_root = args.data_root.expanduser().resolve()
    if args.list or args.dataset is None:
        print_registry()
        if args.dataset is None:
            print("\nExample: python 0_input.py --dataset BinarySubcellular --parse --stats --show-sample")
            return 0
    log(f"data root: {data_root}")
    if not data_root.is_dir():
        log(f"data root not found: {data_root}", "ERROR")
        return 2
    if args.dataset.strip().lower() == "all":
        names = list(DATASET_CONFIGS)
    else:
        names = [resolve_dataset_name(item.strip()) for item in args.dataset.split(",") if item.strip()]
    splits = SPLITS if args.split == "all" else (args.split,)
    log(f"targets: datasets={names}, splits={list(splits)}, parse={args.parse}")
    all_reports: dict[str, Any] = {}
    for name in names:
        all_reports[name] = inspect_dataset(
            name=name, data_root=data_root, splits=splits, parse=args.parse,
            stats=args.stats, show_sample=args.show_sample, max_rows=args.max_rows,
        )
    failures = sum(
        split_result.get("status") == "failed"
        for dataset_report in all_reports.values()
        for split_result in dataset_report["splits"].values()
    )
    successes = sum(
        split_result.get("status") == "success"
        for dataset_report in all_reports.values()
        for split_result in dataset_report["splits"].values()
    )
    print("\n" + "=" * 100)
    log(f"all checks done: success={successes}, failed={failures}", "DONE" if failures == 0 else "WARN")
    if args.save_report:
        output_path = args.save_report.expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(all_reports, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        log(f"JSON report written: {output_path}", "DONE")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
