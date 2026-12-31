#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train/validation pipeline for CF-RationalePLM.

Architecture
------------
ESM-2 backbone + residue rationale selector + PLM/BLOSUM counterfactual
substitution + alternating necessity/stability joint learning.

Defaults
--------
* Physical GPU 3 only (inside the process this is ``cuda:0``).
* All datasets registered in ``input.py``.
* Three independent seeds: 42, 43, 44.
* Best validation checkpoint saved for every dataset/seed.

Recommended smoke test::

    CUDA_VISIBLE_DEVICES=3 python train_val.py \
        --datasets BinarySubcellular --seeds 42 --epochs 2 --max-train-samples 256

Full run::

    CUDA_VISIBLE_DEVICES=3 python train_val.py
"""

from __future__ import annotations

# This must be set before importing torch/transformers. Physical GPU 3 becomes
# logical cuda:0 in this process. An explicit shell variable still takes priority.
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# DPLM ships its modelling code through trust_remote_code, and that bundle is
# written for Python 3.11+, where `datetime.UTC` exists. On 3.10 the import
# fails. The name is nothing but an alias for timezone.utc, so defining it
# before transformers loads the remote module is enough. No-op on 3.11+.
import datetime as _datetime
if not hasattr(_datetime, "UTC"):
    _datetime.UTC = _datetime.timezone.utc

import argparse
import copy
import json
import math
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoModelForMaskedLM, AutoTokenizer, get_cosine_schedule_with_warmup

from model_components import LocalResidualAdapter, HybridPool, LayerMix

from benchmark_reporting import benchmark_row, save_benchmark_table
from input import (
    DATASET_CONFIGS,
    DatasetConfig,
    get_dataset_config,
    load_dataset_split,
    resolve_dataset_name,
)
from evaluation import (
    DEFAULT_SEEDS,
    ResourceMonitor,
    build_prediction_dataframe,
    calculate_metrics,
    find_optimal_threshold,
    get_reporting_metrics,
    save_dataframe,
    save_json,
    save_predictions,
    save_seed_summary,
    save_training_history,
    set_seed,
    summarize_seed_results,
)


AMINO_ACIDS = tuple("ACDEFGHIKLMNPQRSTVWY")
DNA_DATASET = "Crispr"
IGNORE_INDEX = -100
# Scores added to the PLM logits when a residue is substituted.
#   blosum62 : the real BLOSUM62 matrix. Needs biopython and stops without it.
#   identity : same=4, different=-1. All other residues get one constant, so the
#              substitution distribution is the PLM's alone.
BLOSUM_SOURCES = ("blosum62", "identity")


def load_blosum62() -> Any:
    """Load BLOSUM62 or fail. Until 2026-12-14 a missing biopython was swallowed
    and the identity scores were used instead, in every reported run."""
    try:
        from Bio.Align import substitution_matrices
    except ImportError as exc:
        raise ImportError(
            "BLOSUM62 was requested but biopython cannot be imported. Run with "
            "PYTHONPATH=/home/genetics/yiombi/BigPLM/pylib_biopython, or pass "
            "--blosum-source identity to reproduce the runs made before 2026-12-14."
        ) from exc
    return substitution_matrices.load("BLOSUM62")


# =============================================================================
# Dataset and batching
# =============================================================================

class SequenceTaskDataset(Dataset):
    """Model-ready records produced by input.py parsers.

    Residue-level sequences longer than ESM-2's usable residue limit are split
    into overlapping chunks. Protein-level sequences are truncated and the
    truncation is explicitly recorded in the sample ID.
    """

    def __init__(
        self,
        frame: pd.DataFrame,
        config: DatasetConfig,
        max_residues: int = 1_022,
        chunk_overlap: int = 128,
    ) -> None:
        self.config = config
        self.max_residues = max_residues
        self.chunk_overlap = chunk_overlap
        self.records: list[dict[str, Any]] = []
        for row in frame.to_dict("records"):
            self._add_record(row)

    def _add_record(self, row: dict[str, Any]) -> None:
        if self.config.task_type.startswith("residue_"):
            sequence = row["sequence"]
            target = row["target"]
            valid_mask = row.get("valid_mask", [1] * len(sequence))
            step = max(1, self.max_residues - self.chunk_overlap)
            for start in range(0, len(sequence), step):
                end = min(len(sequence), start + self.max_residues)
                record = {
                    "sample_id": f"{row['sample_id']}__{start}_{end}",
                    "parent_sample_id": row["sample_id"],
                    "sequence": sequence[start:end],
                    "target": target[start:end],
                    "valid_mask": valid_mask[start:end],
                }
                self.records.append(record)
                if end == len(sequence):
                    break
            return

        record = dict(row)
        if "sequence" in record and len(record["sequence"]) > self.max_residues:
            record["sequence"] = record["sequence"][: self.max_residues]
            record["sample_id"] = f"{record['sample_id']}__truncated_{self.max_residues}"
        for key in ("sequence_a", "sequence_b"):
            if key in record and len(record[key]) > self.max_residues:
                record[key] = record[key][: self.max_residues]
                record["sample_id"] = f"{record['sample_id']}__{key}_truncated_{self.max_residues}"
        self.records.append(record)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.records[index]


class SequenceCollator:
    def __init__(self, tokenizer: Any, config: DatasetConfig, max_residues: int = 1_022) -> None:
        self.tokenizer = tokenizer
        self.config = config
        self.max_tokens = max_residues + 2

    def _tokenize(self, sequences: Sequence[str]) -> dict[str, torch.Tensor]:
        return self.tokenizer(
            list(sequences), padding=True, truncation=True,
            max_length=self.max_tokens, return_tensors="pt",
        )

    def __call__(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        batch: dict[str, Any] = {"sample_ids": [record["sample_id"] for record in records]}
        if self.config.input_type in {"protein_pair", "antibody_pair"}:
            token_a = self._tokenize([record["sequence_a"] for record in records])
            token_b = self._tokenize([record["sequence_b"] for record in records])
            batch.update({
                "input_ids_a": token_a["input_ids"], "attention_mask_a": token_a["attention_mask"],
                "input_ids_b": token_b["input_ids"], "attention_mask_b": token_b["attention_mask"],
            })
        else:
            token = self._tokenize([record["sequence"] for record in records])
            batch.update(input_ids=token["input_ids"], attention_mask=token["attention_mask"])

        task = self.config.task_type
        if task == "multioutput_regression":
            batch["targets"] = torch.tensor([record["target"] for record in records], dtype=torch.float32)
        elif task == "regression":
            batch["targets"] = torch.tensor([record["target"] for record in records], dtype=torch.float32)
        elif task in {"binary_classification", "multiclass_classification"}:
            dtype = torch.float32 if task == "binary_classification" else torch.long
            batch["targets"] = torch.tensor([record["target"] for record in records], dtype=dtype)
        elif task.startswith("residue_"):
            token_length = batch["input_ids"].shape[1]
            labels = torch.full((len(records), token_length), IGNORE_INDEX, dtype=torch.long)
            valid_mask = torch.zeros((len(records), token_length), dtype=torch.bool)
            sequences = []
            for row_index, record in enumerate(records):
                length = min(len(record["target"]), token_length - 2)
                labels[row_index, 1 : 1 + length] = torch.tensor(record["target"][:length], dtype=torch.long)
                record_valid = torch.tensor(record.get("valid_mask", [1] * length)[:length], dtype=torch.bool)
                valid_mask[row_index, 1 : 1 + length] = record_valid
                sequences.append(record["sequence"][:length])
            labels.masked_fill_(~valid_mask, IGNORE_INDEX)
            batch.update(targets=labels, valid_mask=valid_mask, sequences=sequences)
        else:
            raise ValueError(f"Unsupported task: {task}")
        return batch


def _smoke_sample_frame(frame, limit, task_type, split):
    """Reproducible debug subset with one example of every observed class."""
    if limit is None:
        return frame
    n = min(int(limit), len(frame))
    if n < 1:
        raise ValueError("Debug sample limit must be positive")
    if n == len(frame):
        return frame.copy()
    pool = frame.reset_index(drop=True)
    if task_type in {"binary_classification", "multiclass_classification"}:
        groups = list(pool.groupby("target", sort=True))
        if n < len(groups):
            raise ValueError(f"{split}: sample limit {n} < {len(groups)} classes; increase the limit")
        anchors = pd.concat([group.sample(n=1, random_state=42) for _, group in groups])
        rest = pool.drop(index=anchors.index).sample(n=n-len(anchors), random_state=43)
        result = pd.concat([anchors, rest]).sample(frac=1, random_state=44).reset_index(drop=True)
        print(f"[DEBUG] {split} sample class counts: {result['target'].value_counts().sort_index().to_dict()}")
        return result
    return pool.sample(n=n, random_state=42).reset_index(drop=True)


def create_dataloaders(
    config: DatasetConfig,
    tokenizer: Any,
    data_root: Path,
    batch_size: int,
    num_workers: int,
    max_residues: int,
    chunk_overlap: int,
    max_train_samples: int | None = None,
    max_valid_samples: int | None = None,
) -> tuple[DataLoader, DataLoader, SequenceTaskDataset, SequenceTaskDataset, pd.DataFrame, pd.DataFrame]:
    train_frame, _ = load_dataset_split(config.name, "train", data_root, parse=True, validate=True)
    valid_frame, _ = load_dataset_split(config.name, "valid", data_root, parse=True, validate=True)
    # FIX_SMOKE_SAMPLING_20260916: determine output space BEFORE debug sampling.
    full_num_classes = None
    if config.task_type == "multiclass_classification":
        full_labels = train_frame["target"].astype(int)
        if full_labels.empty or int(full_labels.min()) < 0:
            raise ValueError("Multiclass training labels must be nonempty and nonnegative")
        full_num_classes = int(config.num_classes or (int(full_labels.max()) + 1))
        valid_labels = valid_frame["target"].astype(int)
        if full_num_classes < 2 or int(full_labels.max()) >= full_num_classes:
            raise ValueError("Invalid multiclass output dimension")
        if (valid_labels < 0).any() or (valid_labels >= full_num_classes).any():
            raise ValueError("Validation label outside full training class range")
    train_frame = _smoke_sample_frame(train_frame, max_train_samples, config.task_type, "train")
    valid_frame = _smoke_sample_frame(valid_frame, max_valid_samples, config.task_type, "valid")
    if full_num_classes is not None:
        train_frame.attrs["full_num_classes"] = full_num_classes
        print(f"[INFO] {config.name}: output classes={full_num_classes} (before sampling)")
    train_dataset = SequenceTaskDataset(train_frame, config, max_residues, chunk_overlap)
    valid_dataset = SequenceTaskDataset(valid_frame, config, max_residues, chunk_overlap)
    collator = SequenceCollator(tokenizer, config, max_residues)
    common = dict(batch_size=batch_size, num_workers=num_workers, collate_fn=collator, pin_memory=True)
    train_loader = DataLoader(train_dataset, shuffle=True, drop_last=False, **common)
    valid_loader = DataLoader(valid_dataset, shuffle=False, drop_last=False, **common)
    return train_loader, valid_loader, train_dataset, valid_dataset, train_frame, valid_frame


def infer_task_dimensions(config: DatasetConfig, train_frame: pd.DataFrame, valid_frame: pd.DataFrame) -> tuple[int, list[str] | None]:
    if config.task_type == "binary_classification":
        return 1, None
    if config.task_type == "multiclass_classification":
        num_classes = train_frame.attrs.get("full_num_classes", config.num_classes)
        if num_classes is None:
            num_classes = int(train_frame["target"].astype(int).max()) + 1
        if int(num_classes) < 2:
            raise ValueError("Multiclass output requires at least two classes")
        return int(num_classes), None
    if config.task_type == "residue_multiclass_classification":
        return int(config.num_classes or 3), None
    if config.task_type == "multioutput_regression":
        return len(config.target_columns), list(config.target_columns)
    return int(config.num_classes or 1), None


def compute_target_normalization(config: DatasetConfig, train_frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    if config.task_type == "regression":
        values = np.asarray(train_frame["target"].tolist(), dtype=np.float32).reshape(-1, 1)
    elif config.task_type == "multioutput_regression":
        values = np.asarray(train_frame["target"].tolist(), dtype=np.float32)
    else:
        return np.zeros(1, dtype=np.float32), np.ones(1, dtype=np.float32)
    mean = np.nanmean(values, axis=0).astype(np.float32)
    std = np.nanstd(values, axis=0).astype(np.float32)
    std[std < 1e-8] = 1.0
    return mean, std


def move_batch(batch: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    return {key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value for key, value in batch.items()}


# =============================================================================
# CF-RationalePLM model
# =============================================================================

class ResidueRationaleSelector(nn.Module):
    def __init__(self, hidden_size: int, selector_dim: int = 128, dropout: float = 0.1) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.LayerNorm(hidden_size), nn.Linear(hidden_size, selector_dim),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(selector_dim, 1),
        )

    def forward(self, hidden: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        logits = self.network(hidden).squeeze(-1)
        scores = torch.sigmoid(logits) * valid_mask.float()
        return scores


class CFRationalePLM(nn.Module):
    def __init__(
        self,
        backbone_name: str,
        tokenizer: Any,
        config: DatasetConfig,
        output_dim: int,
        target_mean: np.ndarray,
        target_std: np.ndarray,
        selector_dim: int = 128,
        dropout: float = 0.1,
        selection_ratio: float = 0.10,
        plm_weight: float = 1.0,
        blosum_weight: float = 0.5,
        temperature: float = 1.0,
        plm_substitution_mode: str = "masked",
        local_adapter: bool = True,
        hybrid_pool: bool = True,
        adapter_dim: int = 128,
        layer_mix: bool = False,
        rank_loss_weight: float = 0.0,
        scale_weighted_loss: bool = False,
        blosum_source: str = "blosum62",
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.config = config
        self.task_type = config.task_type
        self.input_type = config.input_type
        self.output_dim = output_dim
        self.selection_ratio = selection_ratio
        self.plm_weight = plm_weight
        self.blosum_weight = blosum_weight
        self.temperature = temperature
        self.plm_substitution_mode = plm_substitution_mode
        self.tokenizer = tokenizer

        # trust_remote_code: DPLM and other FastPLM-wrapped backbones ship their
        # own modelling code. Ignored by plain ESM-2 checkpoints.
        self.plm = AutoModelForMaskedLM.from_pretrained(backbone_name, trust_remote_code=True)
        hidden_size = int(self.plm.config.hidden_size)
        self.hidden_size = hidden_size
        self.local_adapter = LocalResidualAdapter(hidden_size, adapter_dim, dropout) if local_adapter else None
        self.hybrid_pool = HybridPool(hidden_size) if hybrid_pool and not self.task_type.startswith("residue_") else None
        # hidden_states includes the embedding output, hence +1.
        self.layer_mix = LayerMix(int(self.plm.config.num_hidden_layers) + 1) if layer_mix else None
        self.rank_loss_weight = float(rank_loss_weight)
        self.scale_weighted_loss = bool(scale_weighted_loss)
        self.selector = ResidueRationaleSelector(hidden_size, selector_dim, dropout)
        self.dropout = nn.Dropout(dropout)
        head_input = hidden_size * 3 if self.input_type in {"protein_pair", "antibody_pair"} else hidden_size
        self.head = nn.Sequential(
            nn.LayerNorm(head_input), nn.Dropout(dropout),
            nn.Linear(head_input, hidden_size), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_size, output_dim),
        )
        self.register_buffer("target_mean", torch.as_tensor(target_mean, dtype=torch.float32).view(-1))
        self.register_buffer("target_std", torch.as_tensor(target_std, dtype=torch.float32).view(-1))
        alphabet = tuple("ACGT") if config.name == DNA_DATASET else AMINO_ACIDS
        self.register_buffer("valid_token_mask", self._build_valid_token_mask(tokenizer, alphabet), persistent=False)
        # BLOSUM62 is undefined for DNA and never read at weight 0.
        self.blosum_source = "identity" if config.name == DNA_DATASET or blosum_weight == 0 else blosum_source
        self.register_buffer("blosum_scores", self._build_blosum_matrix(tokenizer, alphabet, self.blosum_source), persistent=False)

    def predictor_modules(self):
        return [module for module in (self.plm, self.head, self.local_adapter, self.hybrid_pool, self.layer_mix) if module is not None]

    def extra_predictor_parameters(self):
        return [p for module in (self.local_adapter, self.hybrid_pool, self.layer_mix) if module is not None for p in module.parameters()]

    def predictor_parameters(self):
        return [p for module in self.predictor_modules() for p in module.parameters()]

    def predictor_train(self, mode):
        for module in self.predictor_modules():
            module.train(mode)

    @staticmethod
    def _build_valid_token_mask(tokenizer: Any, alphabet: Sequence[str]) -> torch.Tensor:
        mask = torch.zeros(len(tokenizer), dtype=torch.bool)
        vocab = tokenizer.get_vocab()
        for symbol in alphabet:
            token_id = vocab.get(symbol)
            if token_id is not None:
                mask[token_id] = True
        return mask

    @staticmethod
    def _build_blosum_matrix(tokenizer: Any, alphabet: Sequence[str], blosum_source: str) -> torch.Tensor:
        if blosum_source not in BLOSUM_SOURCES:
            raise ValueError(f"Unknown blosum_source {blosum_source!r}; expected one of {BLOSUM_SOURCES}")
        blosum = load_blosum62() if blosum_source == "blosum62" else None
        vocab_size = len(tokenizer)
        matrix = torch.full((vocab_size, vocab_size), -20.0, dtype=torch.float32)
        vocab = tokenizer.get_vocab()
        for source in alphabet:
            source_id = vocab.get(source)
            if source_id is None:
                continue
            for target in alphabet:
                target_id = vocab.get(target)
                if target_id is None:
                    continue
                if blosum is None:
                    matrix[source_id, target_id] = 4.0 if source == target else -1.0
                else:
                    matrix[source_id, target_id] = float(blosum[source, target])
        return matrix

    def residue_mask(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        special = torch.zeros_like(input_ids, dtype=torch.bool)
        for token_id in self.tokenizer.all_special_ids:
            special |= input_ids.eq(int(token_id))
        return attention_mask.bool() & ~special

    def encode_ids(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        outputs = self.plm(
            input_ids=input_ids, attention_mask=attention_mask,
            output_hidden_states=True, return_dict=True,
        )
        hidden = self.layer_mix(outputs.hidden_states) if self.layer_mix is not None else outputs.hidden_states[-1]
        valid_mask = self.residue_mask(input_ids, attention_mask)
        if self.local_adapter is not None:
            hidden = self.local_adapter(hidden, valid_mask)
        scores = self.selector(hidden, valid_mask)
        return hidden, outputs.logits, scores

    def encode_embeddings(self, embeddings: torch.Tensor, attention_mask: torch.Tensor, valid_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Hugging Face ESM exposes its base encoder as .esm.
        # The counterfactual path must read the same representation as encode_ids,
        # otherwise the selector would be judged on a different feature space.
        outputs = self.plm.esm(
            inputs_embeds=embeddings, attention_mask=attention_mask,
            output_hidden_states=self.layer_mix is not None, return_dict=True,
        )
        hidden = self.layer_mix(outputs.hidden_states) if self.layer_mix is not None else outputs.last_hidden_state
        if self.local_adapter is not None:
            hidden = self.local_adapter(hidden, valid_mask)
        scores = self.selector(hidden, valid_mask)
        return hidden, scores

    def rationale_pool(self, hidden: torch.Tensor, scores: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        if self.hybrid_pool is not None:
            return self.hybrid_pool(hidden, scores, valid_mask)
        weights = scores * valid_mask.float()
        denominator = weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
        return (hidden * weights.unsqueeze(-1)).sum(dim=1) / denominator

    def pair_fusion(self, first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
        return torch.cat([first + second, torch.abs(first - second), first * second], dim=-1)

    def predict_hidden(self, hidden: torch.Tensor, scores: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        if self.task_type.startswith("residue_"):
            return self.head(self.dropout(hidden))
        pooled = self.rationale_pool(hidden, scores, valid_mask)
        output = self.head(self.dropout(pooled))
        return output.squeeze(-1) if self.output_dim == 1 else output

    def forward(self, batch: Mapping[str, Any]) -> dict[str, Any]:
        if self.input_type in {"protein_pair", "antibody_pair"}:
            hidden_a, logits_a, scores_a = self.encode_ids(batch["input_ids_a"], batch["attention_mask_a"])
            hidden_b, logits_b, scores_b = self.encode_ids(batch["input_ids_b"], batch["attention_mask_b"])
            mask_a = self.residue_mask(batch["input_ids_a"], batch["attention_mask_a"])
            mask_b = self.residue_mask(batch["input_ids_b"], batch["attention_mask_b"])
            pooled_a = self.rationale_pool(hidden_a, scores_a, mask_a)
            pooled_b = self.rationale_pool(hidden_b, scores_b, mask_b)
            prediction = self.head(self.dropout(self.pair_fusion(pooled_a, pooled_b)))
            if self.output_dim == 1:
                prediction = prediction.squeeze(-1)
            return {
                "prediction": prediction,
                "branches": [
                    dict(input_ids=batch["input_ids_a"], attention_mask=batch["attention_mask_a"], hidden=hidden_a, lm_logits=logits_a, scores=scores_a, valid_mask=mask_a),
                    dict(input_ids=batch["input_ids_b"], attention_mask=batch["attention_mask_b"], hidden=hidden_b, lm_logits=logits_b, scores=scores_b, valid_mask=mask_b),
                ],
            }
        hidden, lm_logits, scores = self.encode_ids(batch["input_ids"], batch["attention_mask"])
        valid_mask = self.residue_mask(batch["input_ids"], batch["attention_mask"])
        prediction = self.predict_hidden(hidden, scores, valid_mask)
        return {
            "prediction": prediction,
            "branches": [dict(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], hidden=hidden, lm_logits=lm_logits, scores=scores, valid_mask=valid_mask)],
        }

    def _selection_mask(self, scores: torch.Tensor, valid_mask: torch.Tensor, mode: str, differentiable: bool) -> torch.Tensor:
        hard = torch.zeros_like(scores)
        for row in range(scores.shape[0]):
            #indices = torch.flatnonzero(valid_mask[row])
            indices = torch.nonzero(valid_mask[row], as_tuple=True)[0]
            if len(indices) == 0:
                continue
            k = max(1, int(math.ceil(len(indices) * self.selection_ratio)))
            if mode == "top":
                chosen = indices[torch.topk(scores[row, indices], k=k, largest=True).indices]
            elif mode == "bottom":
                chosen = indices[torch.topk(scores[row, indices], k=k, largest=False).indices]
            elif mode == "random":
                chosen = indices[torch.randperm(len(indices), device=scores.device)[:k]]
            else:
                raise ValueError(f"Unknown selection mode: {mode}")
            hard[row, chosen] = 1.0
        if differentiable and mode == "top":
            soft = scores * valid_mask.float()
            return hard + soft - soft.detach()
        return hard

    def _replacement_embeddings(self, branch: Mapping[str, torch.Tensor], selection_mask: torch.Tensor) -> torch.Tensor:
        input_ids = branch["input_ids"]
        if self.plm_substitution_mode == "masked":
            masked_ids = input_ids.clone()
            masked_ids[selection_mask.detach().gt(0.5)] = int(self.tokenizer.mask_token_id)
            # Replacement probabilities are a generator target, not a route for
            # optimizing the predictor. This avoids a second-order graph.
            with torch.no_grad():
                masked_output = self.plm(
                    input_ids=masked_ids,
                    attention_mask=branch["attention_mask"],
                    return_dict=True,
                )
            lm_logits = masked_output.logits
        elif self.plm_substitution_mode == "approximate":
            lm_logits = branch["lm_logits"].detach()
        else:
            raise ValueError(f"Unknown PLM substitution mode: {self.plm_substitution_mode}")
        source_blosum = self.blosum_scores[input_ids]
        combined = self.plm_weight * lm_logits + self.blosum_weight * source_blosum
        valid_tokens = self.valid_token_mask.view(1, 1, -1)
        combined = combined.masked_fill(~valid_tokens, -1e4)
        combined = combined.scatter(-1, input_ids.unsqueeze(-1), -1e4)
        probability = torch.softmax(combined / self.temperature, dim=-1)
        embedding_weight = self.plm.get_input_embeddings().weight
        return probability @ embedding_weight

    def _perturb_branch(self, branch: Mapping[str, torch.Tensor], mode: str, differentiable: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mask = self._selection_mask(branch["scores"], branch["valid_mask"], mode, differentiable)
        original_embeddings = self.plm.get_input_embeddings()(branch["input_ids"])
        replacement_embeddings = self._replacement_embeddings(branch, mask)
        mixed = original_embeddings * (1.0 - mask.unsqueeze(-1)) + replacement_embeddings * mask.unsqueeze(-1)
        hidden, scores = self.encode_embeddings(mixed, branch["attention_mask"], branch["valid_mask"])
        return hidden, scores, mask

    def counterfactual(self, original: Mapping[str, Any], mode: str, differentiable: bool = False) -> dict[str, Any]:
        perturbed = [self._perturb_branch(branch, mode, differentiable) for branch in original["branches"]]
        if len(perturbed) == 2:
            pooled = [
                self.rationale_pool(hidden, scores, original["branches"][index]["valid_mask"])
                for index, (hidden, scores, _) in enumerate(perturbed)
            ]
            prediction = self.head(self.dropout(self.pair_fusion(pooled[0], pooled[1])))
            if self.output_dim == 1:
                prediction = prediction.squeeze(-1)
        else:
            hidden, scores, _ = perturbed[0]
            prediction = self.predict_hidden(hidden, scores, original["branches"][0]["valid_mask"])
        return {"prediction": prediction, "selection_masks": [item[2] for item in perturbed]}

    def normalize_target(self, target: torch.Tensor) -> torch.Tensor:
        if self.task_type not in {"regression", "multioutput_regression"}:
            return target
        mean = self.target_mean[0] if target.ndim == 1 else self.target_mean
        std = self.target_std[0] if target.ndim == 1 else self.target_std
        return (target - mean) / std

    def denormalize_prediction(self, prediction: torch.Tensor) -> torch.Tensor:
        if self.task_type not in {"regression", "multioutput_regression"}:
            return prediction
        mean = self.target_mean[0] if prediction.ndim == 1 else self.target_mean
        std = self.target_std[0] if prediction.ndim == 1 else self.target_std
        return prediction * std + mean


# =============================================================================
# Losses and alternating optimization
# =============================================================================

def correlation_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """1 - Pearson correlation inside the batch, averaged over output columns.

    Betalactamase, Stability and fluorescence are scored by Spearman rank
    correlation, but smooth L1 optimises absolute error, which is a different
    objective. Pearson is differentiable and moves monotonically with Spearman
    for these targets, so it is usable as an auxiliary term. Needs at least
    three finite samples; returns zero otherwise so tiny batches are no-ops.
    """
    pred = prediction.float().reshape(prediction.shape[0], -1)
    true = target.float().reshape(target.shape[0], -1)
    if pred.shape[0] < 3:
        return pred.sum() * 0.0
    pred = pred - pred.mean(dim=0, keepdim=True)
    true = true - true.mean(dim=0, keepdim=True)
    denominator = (pred.norm(dim=0) * true.norm(dim=0)).clamp_min(1e-6)
    return (1.0 - (pred * true).sum(dim=0) / denominator).mean()


def task_loss(model: CFRationalePLM, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    task = model.task_type
    if task == "binary_classification":
        return F.binary_cross_entropy_with_logits(prediction, target.float())
    if task == "multiclass_classification":
        return F.cross_entropy(prediction, target.long())
    if task == "regression":
        normalized = model.normalize_target(target.float())
        loss = F.smooth_l1_loss(prediction, normalized)
        if getattr(model, "rank_loss_weight", 0.0) > 0:
            loss = loss + model.rank_loss_weight * correlation_loss(prediction, normalized)
        return loss
    if task == "multioutput_regression":
        normalized = model.normalize_target(target.float())
        if getattr(model, "scale_weighted_loss", False):
            # mean_mae averages MAE in raw units, i.e. (1/D) * sum_d std_d * mae_norm_d.
            # Equal weights in normalised space therefore under-weight the outputs
            # that dominate the reported metric. Re-weight by std, rescaled to keep
            # the overall loss magnitude comparable.
            elementwise = F.smooth_l1_loss(prediction, normalized, reduction="none")
            weights = model.target_std.to(elementwise.dtype).clamp_min(1e-6)
            weights = weights / weights.mean()
            loss = (elementwise * weights).mean()
        else:
            loss = F.smooth_l1_loss(prediction, normalized)
        if getattr(model, "rank_loss_weight", 0.0) > 0:
            loss = loss + model.rank_loss_weight * correlation_loss(prediction, normalized)
        return loss
    if task in {"residue_binary_classification", "residue_multiclass_classification"}:
        valid = target.ne(IGNORE_INDEX)
        if not valid.any():
            return prediction.sum() * 0.0
        return F.cross_entropy(prediction[valid], target[valid].long())
    raise ValueError(task)


def distribution_distance(
    model: CFRationalePLM,
    original: torch.Tensor,
    perturbed: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    task = model.task_type

    if task == "binary_classification":
        target_probability = torch.sigmoid(
            original.float()
        ).detach()

        return F.binary_cross_entropy_with_logits(
            perturbed.float(),
            target_probability,
            reduction="mean",
        )

    if task == "multiclass_classification":
        return F.kl_div(
            F.log_softmax(perturbed.float(), dim=-1),
            F.softmax(original.detach().float(), dim=-1),
            reduction="batchmean",
        )

    if task.startswith("residue_"):
        if valid_mask is None:
            raise ValueError("Residue counterfactual loss requires an output-valid mask")
        token_kl = F.kl_div(
            F.log_softmax(perturbed.float(), dim=-1),
            F.softmax(original.detach().float(), dim=-1), reduction="none",
        ).sum(-1)
        return (token_kl * valid_mask).sum() / valid_mask.sum().clamp_min(1)

    return F.smooth_l1_loss(
        perturbed.float(),
        original.detach().float(),
    )


def per_sample_change(model: CFRationalePLM, original: torch.Tensor, perturbed: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
    task = model.task_type
    if task == "binary_classification":
        return torch.abs(torch.sigmoid(original) - torch.sigmoid(perturbed))
    if task == "multiclass_classification":
        return torch.mean(torch.abs(F.softmax(original, -1) - F.softmax(perturbed, -1)), dim=-1)
    if task.startswith("residue_"):
        if valid_mask is None:
            raise ValueError("Residue sensitivity requires an output-valid mask")
        change = torch.abs(F.softmax(original.float(), -1) - F.softmax(perturbed.float(), -1)).mean(-1)
        return (change * valid_mask).sum(-1) / valid_mask.sum(-1).clamp_min(1)
    change = torch.abs(original - perturbed)
    return change.mean(dim=-1) if change.ndim > 1 else change


def sparsity_loss(original: Mapping[str, Any], target_ratio: float) -> torch.Tensor:
    losses = []
    for branch in original["branches"]:
        valid = branch["valid_mask"].float()
        selected_ratio = (branch["scores"] * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        losses.append(torch.abs(selected_ratio - target_ratio).mean())
    return torch.stack(losses).mean()


def set_predictor_trainable(model: CFRationalePLM, trainable: bool) -> None:
    for parameter in model.predictor_parameters():
        parameter.requires_grad_(trainable)


def set_selector_trainable(model: CFRationalePLM, trainable: bool) -> None:
    for parameter in model.selector.parameters():
        parameter.requires_grad_(trainable)


def train_one_epoch(
    model: CFRationalePLM,
    loader: DataLoader,
    predictor_optimizer: torch.optim.Optimizer,
    selector_optimizer: torch.optim.Optimizer,
    predictor_scheduler: Any,
    selector_scheduler: Any,
    scaler: Any,
    device: torch.device,
    accumulation_steps: int,
    stability_weight: float,
    necessity_weight: float,
    sparsity_weight: float,
    necessity_margin: float,
    use_amp: bool,
) -> dict[str, float]:
    model.train()
    totals = dict(loss=0.0, task=0.0, stability=0.0, necessity=0.0, sparsity=0.0)
    predictor_optimizer.zero_grad(set_to_none=True)
    selector_optimizer.zero_grad(set_to_none=True)
    amp_context = lambda: torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp)

    for step, raw_batch in enumerate(tqdm(loader, desc="train", leave=False), start=1):
        batch = move_batch(raw_batch, device)
        loss_mask = batch.get("valid_mask")

        # Phase A: predictor learns the supervised task and remains stable to
        # plausible substitutions at low-rationale positions.
        set_predictor_trainable(model, True)
        set_selector_trainable(model, False)
        model.predictor_train(True)
        model.selector.eval()
        with amp_context():
            original = model(batch)
            background = model.counterfactual(original, mode="bottom", differentiable=False)
            supervised = task_loss(model, original["prediction"], batch["targets"])
            stability = distribution_distance(model, original["prediction"], background["prediction"], loss_mask)
            window_size = min(accumulation_steps, len(loader) - ((step - 1) // accumulation_steps) * accumulation_steps)
            predictor_loss = (supervised + stability_weight * stability) / window_size
        scaler.scale(predictor_loss).backward()
        if step % accumulation_steps == 0 or step == len(loader):
            scaler.unscale_(predictor_optimizer)
            torch.nn.utils.clip_grad_norm_(
                model.predictor_parameters(), 1.0
            )
            scaler.step(predictor_optimizer)
            scaler.update()
            predictor_optimizer.zero_grad(set_to_none=True)
            predictor_scheduler.step()

        # Phase B: freeze predictor weights. The selector locates positions
        # whose plausible substitution changes the already learned predictor
        # more than an equally sized random substitution.
        set_predictor_trainable(model, False)
        set_selector_trainable(model, True)
        model.predictor_train(False)
        model.selector.train()
        selector_optimizer.zero_grad(set_to_none=True)
        with amp_context():
            selector_original = model(batch)
            top_cf = model.counterfactual(selector_original, mode="top", differentiable=True)
            random_cf = model.counterfactual(selector_original, mode="random", differentiable=False)
            top_change = per_sample_change(model, selector_original["prediction"].detach(), top_cf["prediction"], loss_mask)
            random_change = per_sample_change(model, selector_original["prediction"].detach(), random_cf["prediction"], loss_mask).detach()
            necessity_values = F.relu(necessity_margin - top_change + random_change)
            if loss_mask is not None:
                supervised_rows = loss_mask.any(-1)
                necessity = (necessity_values * supervised_rows).sum() / supervised_rows.sum().clamp_min(1)
            else:
                necessity = necessity_values.mean()
            sparse = sparsity_loss(selector_original, model.selection_ratio)
            selector_loss = necessity_weight * necessity + sparsity_weight * sparse
        scaler.scale(selector_loss).backward()
        scaler.unscale_(selector_optimizer)
        torch.nn.utils.clip_grad_norm_(model.selector.parameters(), 1.0)
        scaler.step(selector_optimizer)
        scaler.update()
        selector_scheduler.step()

        totals["task"] += float(supervised.detach())
        totals["stability"] += float(stability.detach())
        totals["necessity"] += float(necessity.detach())
        totals["sparsity"] += float(sparse.detach())
        totals["loss"] += float((supervised + stability_weight * stability + necessity_weight * necessity + sparsity_weight * sparse).detach())

    set_predictor_trainable(model, True)
    set_selector_trainable(model, True)
    return {key: value / max(1, len(loader)) for key, value in totals.items()}


# =============================================================================
# Validation and checkpointing
# =============================================================================

@torch.no_grad()
def validate_model(
    model: CFRationalePLM,
    loader: DataLoader,
    config: DatasetConfig,
    device: torch.device,
    threshold_method: str,
    target_names: Sequence[str] | None,
    use_amp: bool,
) -> tuple[dict[str, Any], pd.DataFrame | None, float | None, dict[str, Any]]:
    model.eval()
    sample_ids: list[str] = []
    actual_list: list[np.ndarray] = []
    output_list: list[np.ndarray] = []
    residue_actual: list[np.ndarray] = []
    residue_prob: list[np.ndarray] = []
    total_loss = 0.0
    with ResourceMonitor(stage="validation", gpu_ids=[0]) as monitor:
        for raw_batch in tqdm(loader, desc="valid", leave=False):
            batch = move_batch(raw_batch, device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                result = model(batch)
                loss = task_loss(model, result["prediction"], batch["targets"])
            total_loss += float(loss)
            prediction = model.denormalize_prediction(result["prediction"]).float()
            sample_ids.extend(raw_batch["sample_ids"])
            if config.task_type.startswith("residue_"):
                valid = batch["valid_mask"] & batch["targets"].ne(IGNORE_INDEX)
                probability = torch.softmax(prediction, dim=-1)
                residue_actual.append(batch["targets"][valid].detach().cpu().numpy())
                residue_prob.append(probability[valid].detach().cpu().numpy())
            else:
                actual_list.append(batch["targets"].detach().cpu().numpy())
                if config.task_type == "binary_classification":
                    output_list.append(torch.sigmoid(prediction).detach().cpu().numpy())
                elif config.task_type == "multiclass_classification":
                    output_list.append(torch.softmax(prediction, -1).detach().cpu().numpy())
                else:
                    output_list.append(prediction.detach().cpu().numpy())
    resource = monitor.summary(n_samples=len(loader.dataset))
    resource["validation_loss"] = total_loss / max(1, len(loader))

    threshold: float | None = None
    prediction_frame: pd.DataFrame | None = None
    if config.task_type.startswith("residue_"):
        actual = np.concatenate(residue_actual)
        probability = np.concatenate(residue_prob)
        if config.task_type == "residue_binary_classification":
            positive_probability = probability[:, 1]
            threshold, threshold_info = find_optimal_threshold(actual, positive_probability, threshold_method)
            # Flattened arrays use an all-valid mask for the shared evaluator.
            metrics = calculate_metrics(
                config.name, config.task_type, actual[None, :],
                y_prob=positive_probability[None, :], threshold=threshold,
                valid_mask=np.ones((1, len(actual)), dtype=bool), include_all=True,
            )
        else:
            threshold_info = {}
            metrics = calculate_metrics(
                config.name, config.task_type, actual[None, :],
                y_prob=probability[None, :, :],
                valid_mask=np.ones((1, len(actual)), dtype=bool), include_all=True,
            )
    else:
        actual = np.concatenate([np.atleast_1d(value) for value in actual_list], axis=0)
        output = np.concatenate([np.atleast_1d(value) for value in output_list], axis=0)
        if config.task_type == "binary_classification":
            threshold, threshold_info = find_optimal_threshold(actual, output, threshold_method)
            metrics = calculate_metrics(config.name, config.task_type, actual, y_prob=output, threshold=threshold, include_all=True)
            prediction_frame = build_prediction_dataframe(config.task_type, sample_ids, actual, y_prob=output, threshold=threshold)
        elif config.task_type == "multiclass_classification":
            threshold_info = {}
            metrics = calculate_metrics(config.name, config.task_type, actual, y_prob=output, include_all=True)
            prediction_frame = build_prediction_dataframe(config.task_type, sample_ids, actual, y_prob=output)
        else:
            threshold_info = {}
            metrics = calculate_metrics(config.name, config.task_type, actual, y_pred=output, target_names=target_names, include_all=True)
            prediction_frame = build_prediction_dataframe(config.task_type, sample_ids, actual, y_pred=output, target_names=target_names)
    metrics["validation_loss"] = resource["validation_loss"]
    return metrics, prediction_frame, threshold, {"threshold": threshold_info, "resource": resource}


def primary_score(config: DatasetConfig, metrics: Mapping[str, Any]) -> float:
    metric_name = config.primary_metric
    if metric_name not in metrics:
        raise KeyError(f"Missing checkpoint selection metric {metric_name!r} for {config.name}")
    value = metrics.get(metric_name)
    if value is None or not np.isfinite(float(value)):
        return -float("inf") if config.maximize_metric else float("inf")
    return float(value)


def is_improved(config: DatasetConfig, current: float, best: float) -> bool:
    return current > best if config.maximize_metric else current < best


def checkpoint_payload(
    model: CFRationalePLM,
    config: DatasetConfig,
    args: argparse.Namespace,
    seed: int,
    epoch: int,
    metrics: Mapping[str, Any],
    threshold: float | None,
    output_dim: int,
    target_names: Sequence[str] | None,
) -> dict[str, Any]:
    return {
        "model_state_dict": model.state_dict(),
        "dataset_name": config.name,
        "dataset_config": asdict(config),
        "model_class": "CFRationalePLM",
        "architecture": "ESM-2 + optional local residual adapter/hybrid pool + CF rationale; masked losses v2",
        "backbone_name": args.backbone,
        "output_dim": output_dim,
        "target_names": list(target_names) if target_names else None,
        "target_mean": model.target_mean.detach().cpu(),
        "target_std": model.target_std.detach().cpu(),
        "model_hparams": {
            "selector_dim": args.selector_dim, "dropout": args.dropout,
            "selection_ratio": args.selection_ratio, "plm_weight": args.plm_weight,
            "blosum_weight": args.blosum_weight, "blosum_source": model.blosum_source,
            "temperature": args.temperature,
            "plm_substitution_mode": args.plm_substitution_mode,
            "local_adapter": args.local_adapter, "hybrid_pool": args.hybrid_pool, "adapter_dim": args.adapter_dim,
            "layer_mix": args.layer_mix, "rank_loss_weight": args.rank_loss_weight,
            "scale_weighted_loss": args.scale_weighted_loss,
        },
        "training_hparams": vars(args),
        "seed": seed, "best_epoch": epoch,
        "validation_metrics": dict(metrics), "threshold": threshold,
        "selection_metric": config.primary_metric, "selection_maximize": config.maximize_metric,
    }


# =============================================================================
# Dataset/seed training orchestration
# =============================================================================

def train_dataset_seed(
    config: DatasetConfig,
    seed: int,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    set_seed(seed)
    run_dir = args.output_dir / config.name / "cf_rationale" / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    save_json({**vars(args), "output_dir": str(args.output_dir), "data_root": str(args.data_root), "seed": seed}, run_dir / "run_config.json")

    print("\n" + "=" * 110)
    print(f"DATASET={config.name} | SEED={seed} | GPU={os.environ.get('CUDA_VISIBLE_DEVICES')} | DEVICE={device}")
    print("=" * 110)
    tokenizer = AutoTokenizer.from_pretrained(args.backbone, trust_remote_code=True)
    train_loader, valid_loader, train_dataset, valid_dataset, train_frame, valid_frame = create_dataloaders(
        config, tokenizer, args.data_root, args.batch_size, args.num_workers,
        args.max_residues, args.chunk_overlap, args.max_train_samples, args.max_valid_samples,
    )
    output_dim, target_names = infer_task_dimensions(config, train_frame, valid_frame)
    target_mean, target_std = compute_target_normalization(config, train_frame)
    model = CFRationalePLM(
        args.backbone, tokenizer, config, output_dim, target_mean, target_std,
        selector_dim=args.selector_dim, dropout=args.dropout,
        selection_ratio=args.selection_ratio, plm_weight=args.plm_weight,
        blosum_weight=args.blosum_weight, temperature=args.temperature,
        plm_substitution_mode=args.plm_substitution_mode,
        local_adapter=args.local_adapter, hybrid_pool=args.hybrid_pool, adapter_dim=args.adapter_dim,
        layer_mix=args.layer_mix, rank_loss_weight=args.rank_loss_weight,
        scale_weighted_loss=args.scale_weighted_loss, blosum_source=args.blosum_source,
    ).to(device)
    print(f"Substitution scores: source={model.blosum_source} weight={model.blosum_weight}")

    predictor_parameters = model.predictor_parameters()
    selector_parameters = list(model.selector.parameters())
    predictor_optimizer = AdamW([
        {"params": model.plm.parameters(), "lr": args.backbone_lr},
        {"params": list(model.head.parameters()) + model.extra_predictor_parameters(), "lr": args.head_lr},
    ], weight_decay=args.weight_decay)
    selector_optimizer = AdamW(selector_parameters, lr=args.selector_lr, weight_decay=args.weight_decay)
    updates_per_epoch = max(1, math.ceil(len(train_loader) / args.accumulation_steps))
    predictor_scheduler = get_cosine_schedule_with_warmup(
        predictor_optimizer, max(1, int(args.warmup_ratio * updates_per_epoch * args.epochs)),
        max(1, updates_per_epoch * args.epochs),
    )
    selector_scheduler = get_cosine_schedule_with_warmup(
        selector_optimizer, max(1, int(args.warmup_ratio * len(train_loader) * args.epochs)),
        max(1, len(train_loader) * args.epochs),
    )
    # BF16 on B200 does not need dynamic loss scaling. Keeping the scaler API
    # disabled simplifies the shared optimization code and remains numerically stable.
    scaler = torch.amp.GradScaler("cuda", enabled=False)

    best = -float("inf") if config.maximize_metric else float("inf")
    patience_counter = 0
    history: list[dict[str, Any]] = []
    best_metrics: dict[str, Any] | None = None
    with ResourceMonitor(stage="train_validation", gpu_ids=[0]) as full_monitor:
        for epoch in range(1, args.epochs + 1):
            epoch_start = time.perf_counter()
            train_metrics = train_one_epoch(
                model, train_loader, predictor_optimizer, selector_optimizer,
                predictor_scheduler, selector_scheduler, scaler, device,
                args.accumulation_steps, args.stability_weight, args.necessity_weight,
                args.sparsity_weight, args.necessity_margin, args.amp and device.type == "cuda",
            )
            valid_metrics, valid_frame_pred, threshold, diagnostics = validate_model(
                model, valid_loader, config, device, args.threshold_method,
                target_names, args.amp and device.type == "cuda",
            )
            score = primary_score(config, valid_metrics)
            row = {
                "epoch": epoch, **{f"train_{key}": value for key, value in train_metrics.items()},
                **{f"valid_{key}": value for key, value in valid_metrics.items() if isinstance(value, (int, float))},
                "primary_score": score, "threshold": threshold,
                "epoch_seconds": time.perf_counter() - epoch_start,
                "predictor_lr": predictor_optimizer.param_groups[0]["lr"],
                "selector_lr": selector_optimizer.param_groups[0]["lr"],
            }
            history.append(row)
            print(
                f"[{config.name}][seed={seed}][epoch={epoch:03d}] "
                f"loss={train_metrics['loss']:.5f} task={train_metrics['task']:.5f} "
                f"stab={train_metrics['stability']:.5f} nec={train_metrics['necessity']:.5f} "
                f"sparse={train_metrics['sparsity']:.5f} score={score:.5f}"
            )
            save_training_history(history, run_dir / "training_history.csv")
            if is_improved(config, score, best):
                best = score
                best_metrics = dict(valid_metrics)
                patience_counter = 0
                payload = checkpoint_payload(model, config, args, seed, epoch, valid_metrics, threshold, output_dim, target_names)
                torch.save(payload, run_dir / "best_model.pt")
                save_json(valid_metrics, run_dir / "validation_metrics.json")
                save_json(diagnostics, run_dir / "validation_diagnostics.json")
                if valid_frame_pred is not None:
                    save_predictions(valid_frame_pred, run_dir / "validation_predictions.csv")
                print(f"  -> best checkpoint saved: score={best:.6f}")
            else:
                patience_counter += 1
                if patience_counter >= args.patience:
                    print(f"  -> early stopping at epoch {epoch}")
                    break
    resources = full_monitor.summary(n_samples=len(train_dataset) * len(history))
    save_json(resources, run_dir / "train_resource_usage.json")
    if best_metrics is None:
        raise RuntimeError(f"No valid checkpoint produced for {config.name}, seed={seed}")
    return best_metrics


def run_all(args: argparse.Namespace) -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. This training script expects GPU 3.")
    device = torch.device("cuda:0")
    print(f"Physical CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")
    print(f"Logical device={device}, GPU={torch.cuda.get_device_name(0)}")
    print(f"Datasets={args.datasets}")
    print(f"Seeds={args.seeds}")
    failures: list[dict[str, Any]] = []

    for dataset_name in args.datasets:
        config = get_dataset_config(dataset_name)
        seed_results: list[dict[str, Any]] = []
        completed_seeds: list[int] = []
        for seed in args.seeds:
            try:
                metrics = train_dataset_seed(config, seed, args, device)
                seed_results.append(metrics)
                completed_seeds.append(seed)
            except Exception as exc:
                failure = {
                    "dataset": config.name, "seed": seed,
                    "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc(),
                }
                failures.append(failure)
                failure_dir = args.output_dir / config.name / "cf_rationale" / f"seed_{seed}"
                failure_dir.mkdir(parents=True, exist_ok=True)
                save_json(failure, failure_dir / "failure.json")
                print(f"[ERROR] {config.name}, seed={seed}: {exc}", file=sys.stderr)
                if not args.continue_on_error:
                    raise
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        if seed_results:
            save_benchmark_table([
                benchmark_row(config.name, m, seed=seed, stage="validation")
                for m, seed in zip(seed_results, completed_seeds)
            ], args.output_dir / config.name / "cf_rationale" / "benchmark_validation_table.csv")
        if len(seed_results) == len(args.seeds):
            seed_frame, summary = summarize_seed_results(seed_results, config.name, completed_seeds)
            save_seed_summary(seed_frame, summary, args.output_dir / config.name / "cf_rationale" / "summary")
        elif seed_results:
            # Partial results are still retained without pretending that a full
            # 3-seed CI was completed.
            save_dataframe(pd.DataFrame(seed_results), args.output_dir / config.name / "cf_rationale" / "partial_seed_metrics.csv")

    save_json(failures, args.output_dir / "training_failures.json")
    print(f"\nTraining completed. failures={len(failures)}")
    return 1 if failures else 0


# =============================================================================
# CLI
# =============================================================================

def parse_dataset_argument(value: str) -> list[str]:
    if value.strip().lower() == "all":
        return list(DATASET_CONFIGS)
    return [resolve_dataset_name(item.strip()) for item in value.split(",") if item.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train CF-RationalePLM on DeepProtein datasets.")
    parser.add_argument("--datasets", default="all", help="Comma-separated dataset names. Default: all registered datasets.")
    parser.add_argument("--data-root", type=Path, default=(Path(__file__).resolve().parent / "../final_dataset").resolve())
    parser.add_argument("--output-dir", type=Path, default=Path("outputs_improved"))
    parser.add_argument("--backbone", default="facebook/esm2_t30_150M_UR50D")
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--accumulation-steps", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-residues", type=int, default=1022)
    parser.add_argument("--chunk-overlap", type=int, default=128)
    parser.add_argument("--backbone-lr", type=float, default=1e-5)
    parser.add_argument("--head-lr", type=float, default=1e-4)
    parser.add_argument("--selector-lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--warmup-ratio", type=float, default=0.10)
    parser.add_argument("--no-local-adapter", dest="local_adapter", action="store_false")
    parser.add_argument("--no-hybrid-pool", dest="hybrid_pool", action="store_false")
    parser.add_argument("--adapter-dim", type=int, default=128)
    parser.add_argument("--layer-mix", action="store_true",
                        help="Learned softmax mix over all backbone layers instead of the last one. Starts at the last layer.")
    parser.add_argument("--rank-loss-weight", type=float, default=0.0,
                        help="Weight of a (1 - Pearson) auxiliary term for regression. Aimed at Spearman-scored tasks.")
    parser.add_argument("--scale-weighted-loss", action="store_true",
                        help="Multioutput regression: weight each output by its target std so the loss matches mean_mae.")
    parser.set_defaults(local_adapter=True, hybrid_pool=True)
    parser.add_argument("--selector-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--selection-ratio", type=float, default=0.10)
    parser.add_argument("--plm-weight", type=float, default=1.0)
    parser.add_argument("--blosum-weight", type=float, default=0.5)
    parser.add_argument("--blosum-source", choices=BLOSUM_SOURCES, default="blosum62",
                        help="blosum62 needs biopython and stops without it; identity reproduces the runs made before 2026-12-14.")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument(
        "--plm-substitution-mode", choices=("masked", "approximate"), default="masked",
        help="masked is scientifically stricter; approximate reuses original-position MLM logits and is faster.",
    )
    parser.add_argument("--stability-weight", type=float, default=0.20)
    parser.add_argument("--necessity-weight", type=float, default=1.0)
    parser.add_argument("--sparsity-weight", type=float, default=0.05)
    parser.add_argument("--necessity-margin", type=float, default=0.10)
    parser.add_argument("--threshold-method", choices=("best_f1", "best_mcc", "youden", "fixed_0.5"), default="best_f1")
    parser.add_argument("--no-amp", dest="amp", action="store_false", help="Disable BF16 autocast.")
    parser.set_defaults(amp=True)
    parser.add_argument("--max-train-samples", type=int, default=None, help="Debug option only.")
    parser.add_argument("--max-valid-samples", type=int, default=None, help="Debug option only.")
    parser.add_argument("--continue-on-error", action="store_true", default=True)
    parser.add_argument("--stop-on-error", dest="continue_on_error", action="store_false")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    args.datasets = parse_dataset_argument(args.datasets)
    args.seeds = [int(item.strip()) for item in str(args.seeds).split(",") if item.strip()]
    args.data_root = args.data_root.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    if not args.data_root.is_dir():
        parser.error(f"Data root not found: {args.data_root}")
    if args.blosum_source == "blosum62" and args.blosum_weight != 0 and set(args.datasets) != {DNA_DATASET}:
        try:
            load_blosum62()
        except ImportError as exc:
            parser.error(str(exc))
    if len(args.seeds) != 3:
        print(f"[WARNING] The study protocol specifies 3 seeds; received {args.seeds}.")
    return run_all(args)


if __name__ == "__main__":
    raise SystemExit(main())
