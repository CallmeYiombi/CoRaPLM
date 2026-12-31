#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""cfr_eval_ext.py -- evaluation extensions, written to leave the original files alone.

It changes nothing in evaluation.py, test.py, train_val.py or input.py, and adds four
things.

1. Per-protein macro metrics
   The residue metrics pool every test residue together. Pooling mixes "ranking proteins
   against each other" with "finding the epitope inside one protein", and the task is the
   latter. A length-only score, constant within a protein, reached IEDB pooled ROC 0.767
   (95% of BiG-Net's 0.781). Macro removes that component by definition.

2. De-duplication of chunk overlap
   Residue tasks slide by step = max_residues - chunk_overlap, so an overlapping stretch
   lands in two chunks and is counted twice. Here the probabilities are averaged by
   (protein, absolute position) and restored to protein coordinates.

3. Protein-level clustered bootstrap
   Residues within a protein are strongly correlated; resampling residues overstates precision.

4. An independent check on the rationale
   The selector is trained by the necessity loss to maximize "top change - random change",
   and test reports the same quantity: the training objective used as the metric.
   IEDB, PDB and liberis have residue ground truth, so measuring how far the selected
   positions overlap real epitopes gives a check independent of the model.

Example (outside the pipeline, baselines only, no model):

    python cfr_eval_ext.py baseline --dataset PDB --data-root ../final_dataset \
        --out reports/baseline_PDB.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import stats
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

# sample_id convention: f"{protein_id}__{start}_{end}"  (train_val.SequenceTaskDataset)
CHUNK_RE = re.compile(r"^(?P<parent>.+)__(?P<start>\d+)_(?P<end>\d+)$")

__all__ = [
    "ResidueCollector", "ResidueRecords", "parse_chunk_id",
    "macro_scores", "cluster_bootstrap_ci", "paired_cluster_bootstrap",
    "extended_residue_metrics", "length_only_diagnostic",
    "rationale_epitope_overlap", "summarize_extended_seeds",
    "positive_drops", "summarize_positive_faithfulness", "DROP_MODES",
]


# =============================================================================
# shared helpers
# =============================================================================

def _np(value: Any) -> np.ndarray:
    """torch.Tensor, numpy or list -> numpy."""
    if value is None:
        return None  # type: ignore[return-value]
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def parse_chunk_id(sample_id: str) -> tuple[str, int]:
    """'Protein 2464__894_1916' -> ('Protein 2464', 894).

    Without a chunk suffix, returns (protein_id, 0). A non-chunk suffix such as
    '__truncated_1022' is also reduced to the protein id.
    """
    text = str(sample_id)
    match = CHUNK_RE.match(text)
    if match:
        return match.group("parent"), int(match.group("start"))
    if "__" in text:
        return text.split("__", 1)[0], 0
    return text, 0


# =============================================================================
# residue record collection (overlap removed, protein id restored)
# =============================================================================

@dataclass
class ResidueRecords:
    """Residue-level predictions restored to protein coordinates."""

    protein_id: np.ndarray          # (N,) str
    position: np.ndarray            # (N,) int, absolute residue index within the protein
    y: np.ndarray                   # (N,) int, 0/1
    prob: np.ndarray                # (N,) float, P(positive)
    score: np.ndarray | None        # (N,) float, selector rationale score if present
    group: np.ndarray               # (N,) int, protein index
    n_proteins: int
    n_duplicates_merged: int        # residues averaged away as chunk overlap

    def per_protein(self) -> list[np.ndarray]:
        return [np.flatnonzero(self.group == g) for g in range(self.n_proteins)]


class ResidueCollector:
    """One call inside the batch loop collects the residue records.

    It is added alongside the original ``residue_actual`` and ``residue_probability``
    accumulation rather than replacing it; the pooled metrics stay as they were.
    """

    def __init__(self) -> None:
        self._pid: list[np.ndarray] = []
        self._pos: list[np.ndarray] = []
        self._y: list[np.ndarray] = []
        self._prob: list[np.ndarray] = []
        self._score: list[np.ndarray] = []
        self._has_score = True

    def add(
        self,
        raw_batch: Mapping[str, Any],
        targets: Any,
        probability: Any,
        valid_mask: Any,
        scores: Any = None,
    ) -> None:
        """Accumulate one batch.

        Parameters
        ----------
        raw_batch : the batch built by the collator (``sample_ids`` required)
        targets : (B, T) labels, IGNORE_INDEX allowed
        probability : (B, T, C) softmax, or (B, T) positive-class probability
        valid_mask : (B, T) bool, as in the original code
            ``batch["valid_mask"] & batch["targets"].ne(IGNORE_INDEX)``
        scores : (B, T) selector rationale score (optional)
        """
        target_array = _np(targets)
        prob_array = _np(probability)
        valid = _np(valid_mask).astype(bool)
        if prob_array.ndim == 3:
            prob_array = prob_array[..., 1] if prob_array.shape[-1] == 2 else prob_array.max(-1)

        n_rows, n_tokens = valid.shape
        row_index = np.broadcast_to(np.arange(n_rows)[:, None], (n_rows, n_tokens))
        token_index = np.broadcast_to(np.arange(n_tokens)[None, :], (n_rows, n_tokens))

        parents, starts = zip(*(parse_chunk_id(s) for s in raw_batch["sample_ids"]))
        parents = np.asarray(parents, dtype=object)
        starts = np.asarray(starts, dtype=np.int64)

        rows = row_index[valid]
        tokens = token_index[valid]
        # token 0 is BOS: residue index = token index - 1, absolute = chunk_start + that
        self._pid.append(parents[rows])
        self._pos.append(starts[rows] + tokens - 1)
        self._y.append(target_array[valid].astype(np.int64))
        self._prob.append(prob_array[valid].astype(np.float64))

        if scores is None:
            self._has_score = False
        elif self._has_score:
            self._score.append(_np(scores)[valid].astype(np.float64))

    def finalize(self) -> ResidueRecords:
        """Average the chunk overlap into one residue set in protein coordinates."""
        if not self._pid:
            raise ValueError("no residues were collected.")
        pid = np.concatenate(self._pid)
        pos = np.concatenate(self._pos)
        y = np.concatenate(self._y)
        prob = np.concatenate(self._prob)
        score = np.concatenate(self._score) if (self._has_score and self._score) else None

        proteins, group = np.unique(pid.astype(str), return_inverse=True)
        key = group.astype(np.int64) * (int(pos.max()) + 2) + pos
        uniq_key, inverse, counts = np.unique(key, return_inverse=True, return_counts=True)

        n_unique = uniq_key.size
        prob_sum = np.zeros(n_unique)
        np.add.at(prob_sum, inverse, prob)
        prob_mean = prob_sum / counts

        y_first = np.zeros(n_unique, dtype=np.int64)
        y_first[inverse] = y                      # labels agree across the overlap
        pos_first = np.zeros(n_unique, dtype=np.int64)
        pos_first[inverse] = pos
        group_first = np.zeros(n_unique, dtype=np.int64)
        group_first[inverse] = group

        score_mean = None
        if score is not None:
            score_sum = np.zeros(n_unique)
            np.add.at(score_sum, inverse, score)
            score_mean = score_sum / counts

        order = np.lexsort((pos_first, group_first))
        return ResidueRecords(
            protein_id=proteins[group_first[order]],
            position=pos_first[order],
            y=y_first[order],
            prob=prob_mean[order],
            score=None if score_mean is None else score_mean[order],
            group=group_first[order],
            n_proteins=int(proteins.size),
            n_duplicates_merged=int(pid.size - n_unique),
        )


# =============================================================================
# macro metrics and the protein-level bootstrap
# =============================================================================

def _per_protein(y: np.ndarray, value: np.ndarray, group: np.ndarray,
                 fn) -> tuple[np.ndarray, np.ndarray]:
    """Per-protein metrics and a mask for "has both classes"."""
    n_groups = int(group.max()) + 1 if group.size else 0
    out = np.full(n_groups, np.nan)
    ok = np.zeros(n_groups, dtype=bool)
    for g in range(n_groups):
        sel = group == g
        yy = y[sel]
        if yy.size == 0 or np.unique(yy).size < 2:
            continue
        out[g] = fn(yy, value[sel])
        ok[g] = True
    return out, ok


def macro_scores(y: np.ndarray, prob: np.ndarray, group: np.ndarray) -> dict[str, Any]:
    """Metrics computed per protein and averaged.

    A score constant within a protein, like length-only, gets macro_roc_auc 0.5 by definition.
    """
    roc, ok = _per_protein(y, prob, group, roc_auc_score)
    ap, _ = _per_protein(y, prob, group, average_precision_score)
    rate, _ = _per_protein(y, prob, group, lambda a, b: float(a.mean()))
    return {
        "macro_roc_auc": float(np.nanmean(roc)) if ok.any() else float("nan"),
        "macro_pr_auc": float(np.nanmean(ap)) if ok.any() else float("nan"),
        "macro_pr_floor": float(np.nanmean(rate)) if ok.any() else float("nan"),
        "n_proteins_scored": int(ok.sum()),
        "n_proteins_total": int(ok.size),
        "_per_protein_roc": roc,
        "_per_protein_ap": ap,
    }


def cluster_bootstrap_ci(y: np.ndarray, prob: np.ndarray, group: np.ndarray,
                         metric: str = "macro_pr_auc", n_boot: int = 1000,
                         seed: int = 42, confidence: float = 0.95) -> dict[str, float]:
    """Percentile CI from resampling proteins.

    Macro metrics are means over proteins, so that vector is resampled directly: exact and fast.
    Pooled metrics re-gather the residues on every draw.
    """
    rng = np.random.default_rng(seed)
    n_groups = int(group.max()) + 1 if group.size else 0
    alpha = 1.0 - confidence

    if metric.startswith("macro_"):
        base = macro_scores(y, prob, group)
        vector = base["_per_protein_ap"] if metric == "macro_pr_auc" else base["_per_protein_roc"]
        point = float(np.nanmean(vector))
        draws = rng.integers(0, n_groups, size=(n_boot, n_groups))
        estimates = np.nanmean(vector[draws], axis=1)
    else:
        fn = roc_auc_score if metric == "roc_auc" else average_precision_score
        members = [np.flatnonzero(group == g) for g in range(n_groups)]
        point = float(fn(y, prob))
        estimates_list = []
        for _ in range(n_boot):
            pick = rng.integers(0, n_groups, size=n_groups)
            index = np.concatenate([members[g] for g in pick])
            if np.unique(y[index]).size < 2:
                continue
            estimates_list.append(fn(y[index], prob[index]))
        estimates = np.asarray(estimates_list) if estimates_list else np.asarray([np.nan])

    return {
        "point": point,
        "ci_lower": float(np.nanpercentile(estimates, 100 * alpha / 2)),
        "ci_upper": float(np.nanpercentile(estimates, 100 * (1 - alpha / 2))),
        "n_groups": n_groups,
        "metric": metric,
    }


def paired_cluster_bootstrap(y: np.ndarray, prob_a: np.ndarray, prob_b: np.ndarray,
                             group: np.ndarray, metric: str = "macro_pr_auc",
                             n_boot: int = 2000, seed: int = 42,
                             confidence: float = 0.95) -> dict[str, Any]:
    """Difference between two models on the same test residues. Far more sensitive than asking whether two CIs overlap."""
    rng = np.random.default_rng(seed)
    n_groups = int(group.max()) + 1 if group.size else 0
    alpha = 1.0 - confidence

    if not metric.startswith("macro_"):
        raise ValueError("the paired comparison is defined for macro metrics.")
    key = "_per_protein_ap" if metric == "macro_pr_auc" else "_per_protein_roc"
    va = macro_scores(y, prob_a, group)[key]
    vb = macro_scores(y, prob_b, group)[key]
    difference = va - vb
    point = float(np.nanmean(difference))
    draws = rng.integers(0, n_groups, size=(n_boot, n_groups))
    estimates = np.nanmean(difference[draws], axis=1)
    p_value = 2.0 * min(float((estimates <= 0).mean()), float((estimates >= 0).mean()))
    lower = float(np.nanpercentile(estimates, 100 * alpha / 2))
    upper = float(np.nanpercentile(estimates, 100 * (1 - alpha / 2)))
    return {
        "delta": point, "ci_lower": lower, "ci_upper": upper,
        "p_two_sided": min(1.0, p_value), "metric": metric, "n_groups": n_groups,
        "verdict": "A>B" if lower > 0 else "B>A" if upper < 0 else "indistinguishable",
    }


def extended_residue_metrics(records: ResidueRecords, threshold: float | None = None,
                             n_boot: int = 1000, seed: int = 42) -> dict[str, Any]:
    """Extension metrics to merge into the original metrics dict."""
    y, prob, group = records.y, records.prob, records.group
    macro = macro_scores(y, prob, group)
    result: dict[str, Any] = {
        "ext_n_residues_dedup": int(y.size),
        "ext_n_duplicates_merged": records.n_duplicates_merged,
        "ext_n_proteins": records.n_proteins,
        "ext_pooled_roc_auc": float(roc_auc_score(y, prob)) if np.unique(y).size > 1 else float("nan"),
        "ext_pooled_pr_auc": float(average_precision_score(y, prob)) if np.unique(y).size > 1 else float("nan"),
        "macro_roc_auc": macro["macro_roc_auc"],
        "macro_pr_auc": macro["macro_pr_auc"],
        "macro_pr_floor": macro["macro_pr_floor"],
        "ext_n_proteins_scored": macro["n_proteins_scored"],
    }
    if threshold is not None:
        predicted = (prob >= threshold).astype(int)
        per_protein_f1 = [
            f1_score(y[group == g], predicted[group == g], zero_division=0)
            for g in range(records.n_proteins)
        ]
        result["ext_macro_positive_f1"] = float(np.mean(per_protein_f1))
    for metric in ("macro_pr_auc", "macro_roc_auc"):
        ci = cluster_bootstrap_ci(y, prob, group, metric, n_boot, seed)
        result[f"ext_{metric}_ci_lower"] = ci["ci_lower"]
        result[f"ext_{metric}_ci_upper"] = ci["ci_upper"]
    return result


# =============================================================================
# length-only diagnostic baseline
# =============================================================================

def length_only_diagnostic(train_frame, records: ResidueRecords,
                           n_bins: int = 20) -> dict[str, Any]:
    """A score that uses protein length alone and is constant within a protein.

    It carries no information about which residue is positive, so macro_roc_auc is 0.5.
    A high pooled value despite that means the pooled metric is not measuring localization.

    train_frame : the train DataFrame from input.load_dataset_split(..., parse=True)
                  ('sequence' and 'target' columns required)
    """
    lengths = np.asarray([len(s) for s in train_frame["sequence"]], dtype=float)
    rates = np.asarray([float(np.mean(t)) for t in train_frame["target"]], dtype=float)
    edges = np.unique(np.quantile(lengths, np.linspace(0, 1, n_bins + 1)))
    bin_of = np.clip(np.searchsorted(edges, lengths, side="right") - 1, 0, len(edges) - 2)
    table = {int(b): float(rates[bin_of == b].mean()) for b in np.unique(bin_of)}
    global_rate = float(rates.mean())

    protein_length = np.zeros(records.n_proteins)
    for g in range(records.n_proteins):
        protein_length[g] = records.position[records.group == g].max() + 1
    protein_bin = np.clip(np.searchsorted(edges, protein_length, side="right") - 1,
                          0, len(edges) - 2)
    protein_score = np.asarray([table.get(int(b), global_rate) for b in protein_bin])
    prob = protein_score[records.group]

    macro = macro_scores(records.y, prob, records.group)
    return {
        "baseline": "length_only (constant within a protein)",
        "pooled_roc_auc": float(roc_auc_score(records.y, prob)),
        "pooled_pr_auc": float(average_precision_score(records.y, prob)),
        "macro_roc_auc": macro["macro_roc_auc"],
        "macro_pr_auc": macro["macro_pr_auc"],
        "macro_pr_floor": macro["macro_pr_floor"],
        "note": "macro_roc_auc is 0.5 by definition; the gap to pooled is the length component.",
    }


# =============================================================================
# independent check on the rationale: overlap with real epitope labels
# =============================================================================

def rationale_epitope_overlap(records: ResidueRecords, selection_ratio: float = 0.10,
                              n_random: int = 100, seed: int = 42) -> dict[str, Any]:
    """Whether the positions the selector picked overlap real epitopes.

    Unlike the top-vs-random drop trained by the necessity loss, this uses external ground
    truth the model never optimized, so the argument is not circular.

    records.score is required: pass branches[0]["scores"] to the collector.
    """
    if records.score is None:
        return {"available": False,
                "reason": "selector scores were not collected. "
                          "collector.add(..., scores=original['branches'][0]['scores']) is needed."}

    rng = np.random.default_rng(seed)
    precision, random_precision, recall, auprc, floors = [], [], [], [], []
    for g in range(records.n_proteins):
        sel = records.group == g
        y = records.y[sel]
        score = records.score[sel]
        n_positive = int(y.sum())
        if n_positive == 0 or n_positive == y.size:
            continue
        k = max(1, int(math.ceil(y.size * selection_ratio)))
        top_k = np.argsort(-score, kind="stable")[:k]
        hit = int(y[top_k].sum())
        precision.append(hit / k)
        recall.append(hit / n_positive)
        floors.append(float(y.mean()))
        auprc.append(float(average_precision_score(y, score)))
        draws = np.asarray([y[rng.choice(y.size, size=k, replace=False)].sum()
                            for _ in range(n_random)]) / k
        random_precision.append(float(draws.mean()))

    if not precision:
        return {"available": False, "reason": "no protein carries both classes."}

    precision = np.asarray(precision)
    random_precision = np.asarray(random_precision)
    test = stats.wilcoxon(precision, random_precision, alternative="greater") \
        if not np.allclose(precision, random_precision) else None
    return {
        "available": True,
        "n_proteins": int(precision.size),
        "selection_ratio": selection_ratio,
        "precision_at_k": float(precision.mean()),
        "random_precision_at_k": float(random_precision.mean()),
        "lift_over_random": float(precision.mean() / max(random_precision.mean(), 1e-9)),
        "recall_at_k": float(np.mean(recall)),
        "macro_auprc_of_scores": float(np.mean(auprc)),
        "macro_auprc_floor": float(np.mean(floors)),
        "wilcoxon_pvalue_greater": float(test.pvalue) if test is not None else 1.0,
        "interpretation": "A precision@k significantly above random means the positions the "
                          "selector picked coincide with real functional residues. This metric "
                          "is independent of the training objective, so it offsets the circularity.",
    }


# =============================================================================
# faithfulness drop for imbalanced residue tasks
# =============================================================================

DROP_MODES = ("positive_only", "pos_prob_all", "abs_change")

_DROP_DOC = {
    "positive_only":
        "Drop in P(positive) restricted to real epitope residues. "
        "Measures directly whether the evidence the model leaned on was removed. Main metric.",
    "pos_prob_all":
        "Drop in P(positive) over all residues; the sign is not tied to the label.",
    "abs_change":
        "Mean |change in P(positive)| over all residues. Label-independent, so class "
        "imbalance does not affect it. The most robust control.",
}


def _positive_probability(output: Any) -> np.ndarray:
    array = _np(output)
    if array.ndim == 3:
        return array[..., 1] if array.shape[-1] == 2 else array.max(-1)
    return array


def positive_drops(original_output: Any, perturbed_output: Any, targets: Any,
                   valid_mask: Any, ignore_index: int = -100) -> dict[str, np.ndarray]:
    """Compute the per-chunk drop under all three definitions at once.

    ``test.residue_sample_drop`` averages **the true-class probability of every residue**.
    IEDB is 2.2% positive, so 97.8% of that is P(negative); substituting the rationale and
    pushing the model further towards "not an epitope" raises the true-class probability of
    the negative majority and **flips the sign of the drop**. PDB, at 7.9%, does not flip.
    That is the metric definition, not the task, so definitions insensitive to imbalance follow.

    Returns
    -------
    {mode: (B,) float array}  -- NaN on rows with no valid residue
    """
    p_original = _positive_probability(original_output)
    p_perturbed = _positive_probability(perturbed_output)
    target_array = _np(targets)
    valid = _np(valid_mask).astype(bool) & (target_array != ignore_index)

    n_rows = valid.shape[0]
    out = {mode: np.full(n_rows, np.nan) for mode in DROP_MODES}
    for row in range(n_rows):
        mask = valid[row]
        if not mask.any():
            continue
        delta = p_original[row][mask] - p_perturbed[row][mask]
        labels = target_array[row][mask]
        out["pos_prob_all"][row] = float(delta.mean())
        out["abs_change"][row] = float(np.abs(delta).mean())
        positive = labels == 1
        if positive.any():
            out["positive_only"][row] = float(delta[positive].mean())
    return out


def summarize_positive_faithfulness(
    top_parts: Sequence[Mapping[str, np.ndarray]],
    random_parts: Sequence[Sequence[Mapping[str, np.ndarray]]],
    bottom_parts: Sequence[Mapping[str, np.ndarray]],
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Apply the original ``evaluation.faithfulness_metrics`` to each of the three definitions.

    Keeping the statistics identical is what lets this be read beside ``faithfulness.json``.
    """
    from evaluation import faithfulness_metrics  # deferred, for standalone CLI use

    result: dict[str, Any] = {
        "drop_definitions": _DROP_DOC,
        "note": "faithfulness.json uses the true-class probability drop over all residues. "
                "On strongly imbalanced tasks that definition can flip sign, so three "
                "alternative definitions are reported alongside it.",
        "modes": {},
    }
    for mode in DROP_MODES:
        top = np.concatenate([part[mode] for part in top_parts])
        bottom = np.concatenate([part[mode] for part in bottom_parts])
        random_stack = np.concatenate(
            [np.stack([repeat[mode] for repeat in batch], axis=1) for batch in random_parts],
            axis=0,
        )
        finite = (np.isfinite(top) & np.isfinite(bottom)
                  & np.all(np.isfinite(random_stack), axis=1))
        if finite.sum() < 2:
            result["modes"][mode] = {"n": int(finite.sum()),
                                     "skipped": "too few valid samples"}
            continue
        metrics = faithfulness_metrics(
            top[finite], random_stack[finite], bottom[finite],
            n_bootstrap=n_bootstrap, seed=seed,
        )
        metrics["definition"] = _DROP_DOC[mode]
        metrics["n_excluded_nan"] = int((~finite).sum())
        result["modes"][mode] = metrics

    primary = result["modes"].get("positive_only", {})
    lower = primary.get("top_minus_random_ci_lower")
    result["verdict_positive_only"] = (
        "undetermined" if lower is None else
        "pass -- top is significantly greater than random" if lower > 0 else
        "fail -- top is not greater than random"
    )
    return result


# =============================================================================
# seed aggregation, in the same format as summarize_seed_results
# =============================================================================

def summarize_extended_seeds(rows: Sequence[Mapping[str, Any]],
                             seeds: Sequence[int],
                             confidence: float = 0.95) -> dict[str, Any]:
    """Seed mean, SD and Student-t CI of the extension metrics."""
    summary: dict[str, Any] = {"seeds": [int(s) for s in seeds], "n_seeds": len(rows),
                               "metrics": {}}
    if not rows:
        return summary
    keys = [k for k in rows[0]
            if isinstance(rows[0][k], (int, float)) and not k.startswith("_")]
    alpha = 1.0 - confidence
    for key in keys:
        values = np.asarray([float(r[key]) for r in rows if key in r], dtype=float)
        values = values[np.isfinite(values)]
        if values.size == 0:
            continue
        mean = float(values.mean())
        sd = float(values.std(ddof=1)) if values.size > 1 else 0.0
        half = (float(stats.t.ppf(1 - alpha / 2, df=values.size - 1)) * sd / math.sqrt(values.size)
                if values.size > 1 else 0.0)
        summary["metrics"][key] = {
            "mean": mean, "sd": sd, "ci_lower": mean - half, "ci_upper": mean + half,
            "formatted": f"{mean:.4f} ± {sd:.4f} (95% CI {mean-half:.4f}–{mean+half:.4f})",
        }
    return summary


# =============================================================================
# CLI: the cheap baselines, length-only included, with no model
# =============================================================================

def _cheap_baseline(dataset: str, data_root: Path, n_bins: int, seed: int) -> dict[str, Any]:
    """Compute length-only and a position plus window logistic regression, with no model."""
    from sklearn.linear_model import LogisticRegression
    from input import load_dataset_split

    train_frame, _ = load_dataset_split(dataset, "train", data_root, parse=True)
    test_frame, _ = load_dataset_split(dataset, "test", data_root, parse=True)

    def to_records(frame) -> ResidueRecords:
        pid, pos, y = [], [], []
        for index, row in enumerate(frame.to_dict("records")):
            target = np.asarray(row["target"], dtype=np.int64)
            pid.append(np.full(target.size, index))
            pos.append(np.arange(target.size))
            y.append(target)
        group = np.concatenate(pid)
        return ResidueRecords(
            protein_id=np.asarray([str(g) for g in group]),
            position=np.concatenate(pos), y=np.concatenate(y),
            prob=np.zeros(group.size), score=None, group=group,
            n_proteins=len(frame), n_duplicates_merged=0,
        )

    test_records = to_records(test_frame)
    result: dict[str, Any] = {
        "dataset": dataset,
        "n_train_proteins": len(train_frame), "n_test_proteins": len(test_frame),
        "n_test_residues": int(test_records.y.size),
        "test_positive_rate": float(test_records.y.mean()),
        "length_only": length_only_diagnostic(train_frame, test_records, n_bins),
    }

    alphabet = "ACDEFGHIKLMNPQRSTVWYX"
    index_of = {a: i for i, a in enumerate(alphabet)}
    window = 7

    def featurize(frame):
        rows = []
        for row in frame.to_dict("records"):
            sequence, length = row["sequence"], len(row["sequence"])
            codes = np.asarray([index_of.get(c, len(alphabet) - 1) for c in sequence])
            for i in range(length):
                feature = np.zeros(4 + 32 + (2 * window + 1) * len(alphabet), dtype=np.float32)
                relative = i / max(length - 1, 1)
                feature[0] = relative
                feature[1] = min(i, 200) / 200
                feature[2] = min(length - 1 - i, 200) / 200
                feature[3] = math.log1p(length) / 10
                feature[4 + min(int(relative * 32), 31)] = 1.0
                for offset_index, offset in enumerate(range(-window, window + 1)):
                    j = i + offset
                    code = codes[j] if 0 <= j < length else len(alphabet) - 1
                    feature[36 + offset_index * len(alphabet) + code] = 1.0
                rows.append(feature)
        return np.asarray(rows)

    x_train = featurize(train_frame)
    y_train = np.concatenate([np.asarray(r["target"]) for r in train_frame.to_dict("records")])
    x_test = featurize(test_frame)
    model = LogisticRegression(max_iter=300, C=1.0, random_state=seed).fit(x_train, y_train)
    prob = model.predict_proba(x_test)[:, 1]
    macro = macro_scores(test_records.y, prob, test_records.group)
    result["pos_plus_window7_logreg"] = {
        "baseline": "position + amino acid +-7 window logistic regression",
        "pooled_roc_auc": float(roc_auc_score(test_records.y, prob)),
        "pooled_pr_auc": float(average_precision_score(test_records.y, prob)),
        "macro_roc_auc": macro["macro_roc_auc"], "macro_pr_auc": macro["macro_pr_auc"],
        "macro_pr_floor": macro["macro_pr_floor"],
    }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="CoRaPLM evaluation extension module")
    sub = parser.add_subparsers(dest="command", required=True)
    baseline = sub.add_parser("baseline", help="compute the cheap baselines with no model")
    baseline.add_argument("--dataset", required=True, help="PDB / IEDB / liberis")
    baseline.add_argument("--data-root", type=Path, required=True)
    baseline.add_argument("--out", type=Path, default=None)
    baseline.add_argument("--n-bins", type=int, default=20)
    baseline.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.command == "baseline":
        report = _cheap_baseline(args.dataset, args.data_root.resolve(), args.n_bins, args.seed)
        text = json.dumps(report, ensure_ascii=False, indent=2)
        print(text)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text, encoding="utf-8")
            print(f"\nwritten: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
