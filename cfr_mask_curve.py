"""Masking performance curves and tolerant epitope +-window metrics.

A module added alongside `cfr_eval_ext.py` and `test.py` without changing either.
It belongs in the same directory.

What it measures
-------------
1. **Masking performance curve** -- substitute the selector's top k% of residues and
   **recompute macro PR and macro ROC**. `faithfulness.json` measured the drop in
   *probability*; this measures the drop in *performance*, as top, random and bottom
   curves, to show on the performance axis which residues carry the performance.

2. **AOPC** -- the mean performance drop across k, the whole curve in one number.

3. **Tolerant epitope +-window metrics** -- precision@k with the true epitope widened
   by +-t residues. Tells whether the selector avoids the epitope *itself* and picks
   its *flanks*. `flank_only` subtracts the original positives: a direct test of that.

4. **Record dump** -- `y / prob / score / position / protein_id` written to npz, so
   later post-hoc diagnostics need only the npz, not another test pass.

CLI
---
    python cfr_mask_curve.py tolerance --npz <records.npz> --tolerances 0,1,2,3
    python cfr_mask_curve.py selfcheck
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy import stats

from cfr_eval_ext import (
    ResidueCollector,
    ResidueRecords,
    macro_scores,
)

__all__ = [
    "MaskCurveRunner",
    "summarize_mask_curve",
    "tolerant_epitope_overlap",
    "save_records_npz",
    "load_records_npz",
]

DEFAULT_RATIOS = (0.05, 0.10, 0.20, 0.30)
MODES = ("top", "random", "bottom")


# =============================================================================
# 1. masking performance curve -- called from the batch loop
# =============================================================================

class MaskCurveRunner:
    """Collect residue predictions separately for each masking ratio and selection mode.

    Calls `model.counterfactual` while temporarily changing `model.selection_ratio`.
    The selector scores are computed once on `original` and reused, so only the ratio
    changes and **the ranking is fixed**. That is what keeps the curve interpretable.

    Cost: counterfactual calls per batch = len(ratios) * (2 + random_repeats).
    20 at the defaults (4 ratios, 3 repeats). Inference only, so cheap next to training,
    but it adds up on IEDB (819 chunks); `--mask-curve-random-repeats` controls it.
    """

    def __init__(
        self,
        ratios: Sequence[float] = DEFAULT_RATIOS,
        random_repeats: int = 3,
        modes: Sequence[str] = MODES,
    ) -> None:
        self.ratios = [float(r) for r in ratios]
        self.random_repeats = int(random_repeats)
        self.modes = tuple(modes)
        self.collectors: dict[tuple[str, float], list[ResidueCollector]] = {}
        for ratio in self.ratios:
            for mode in self.modes:
                n = self.random_repeats if mode == "random" else 1
                self.collectors[(mode, ratio)] = [ResidueCollector() for _ in range(n)]
        self._n_batches = 0

    def run_batch(
        self,
        model: Any,
        original: Mapping[str, Any],
        raw_batch: Mapping[str, Any],
        batch: Mapping[str, Any],
        valid: Any,
        to_probability: Callable[[Any], Any],
        seed: int,
        autocast: Callable[[], Any],
    ) -> None:
        """Accumulate the counterfactual predictions of one batch for every (mode, ratio).

        Parameters
        ----------
        model : CFRationalePLM
        original : the result of `model(batch)`
        raw_batch : the collator's batch (`sample_ids` required)
        batch : the batch moved to the device
        valid : `batch["valid_mask"] & batch["targets"].ne(IGNORE_INDEX)`
        to_probability : `output_for_evaluation` from test.py, partially applied
        seed : the checkpoint seed, so the random control is reproducible
        autocast : a context-manager factory taking no arguments
        """
        import torch  # deferred: this module is also used with numpy alone

        scores = original["branches"][0]["scores"]
        saved_ratio = model.selection_ratio
        try:
            for ratio in self.ratios:
                model.selection_ratio = float(ratio)
                for mode in self.modes:
                    for repeat, collector in enumerate(self.collectors[(mode, ratio)]):
                        if mode == "random":
                            tag = (seed * 100_003
                                   + self._n_batches * 101
                                   + int(ratio * 1000) * 7
                                   + repeat)
                            torch.manual_seed(tag)
                            if torch.cuda.is_available():
                                torch.cuda.manual_seed_all(tag)
                        with autocast():
                            cf = model.counterfactual(original, mode=mode, differentiable=False)
                            output = to_probability(cf["prediction"])
                        collector.add(raw_batch, batch["targets"], output, valid, scores=scores)
        finally:
            model.selection_ratio = saved_ratio
        self._n_batches += 1

    def finalize(self) -> dict[tuple[str, float], list[ResidueRecords]]:
        return {key: [c.finalize() for c in group] for key, group in self.collectors.items()}


def _ap_vector(records: ResidueRecords) -> np.ndarray:
    """Per-protein average precision (NaN where a protein has only one class)."""
    return macro_scores(records.y, records.prob, records.group)["_per_protein_ap"]


def _roc_vector(records: ResidueRecords) -> np.ndarray:
    return macro_scores(records.y, records.prob, records.group)["_per_protein_roc"]


def _paired_delta(reference: np.ndarray, treatment: np.ndarray,
                  n_boot: int = 2000, seed: int = 42,
                  confidence: float = 0.95) -> dict[str, float]:
    """CI of (reference - treatment) from resampling proteins.

    reference = the unmasked (or random) condition, treatment = top masking.
    delta > 0 means performance fell further under the treatment.
    """
    difference = reference - treatment
    finite = np.isfinite(difference)
    if not finite.any():
        return {"delta": float("nan"), "ci_lower": float("nan"),
                "ci_upper": float("nan"), "p_two_sided": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    n = difference.size
    alpha = 1.0 - confidence
    draws = rng.integers(0, n, size=(n_boot, n))
    with np.errstate(invalid="ignore"):
        estimates = np.nanmean(difference[draws], axis=1)
    p_value = 2.0 * min(float(np.mean(estimates <= 0)), float(np.mean(estimates >= 0)))
    return {
        "delta": float(np.nanmean(difference)),
        "ci_lower": float(np.nanpercentile(estimates, 100 * alpha / 2)),
        "ci_upper": float(np.nanpercentile(estimates, 100 * (1 - alpha / 2))),
        "p_two_sided": float(min(1.0, p_value)),
        "n": int(finite.sum()),
    }


def summarize_mask_curve(
    runner: MaskCurveRunner,
    base_records: ResidueRecords,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Summary of the masking performance curve.

    Returns
    ---------
    ``base``        macro metrics without masking
    ``curve``       macro PR and ROC for top/random/bottom at each ratio
    ``paired``      protein-resampled CI of (random - top) and (base - top) per ratio
    ``aopc``        performance drop averaged over ratios
    ``verdict``     the main reading: is the top drop significant against random
    """
    finalized = runner.finalize()

    base_macro = macro_scores(base_records.y, base_records.prob, base_records.group)
    base_ap = base_macro["_per_protein_ap"]
    base_roc = base_macro["_per_protein_roc"]

    curve: dict[str, Any] = {}
    ap_vectors: dict[tuple[str, float], np.ndarray] = {}
    roc_vectors: dict[tuple[str, float], np.ndarray] = {}

    for ratio in runner.ratios:
        entry: dict[str, Any] = {}
        for mode in runner.modes:
            group = finalized[(mode, ratio)]
            aps = np.vstack([_ap_vector(r) for r in group])
            rocs = np.vstack([_roc_vector(r) for r in group])
            with np.errstate(invalid="ignore"):
                ap_mean_vector = np.nanmean(aps, axis=0)
                roc_mean_vector = np.nanmean(rocs, axis=0)
            ap_vectors[(mode, ratio)] = ap_mean_vector
            roc_vectors[(mode, ratio)] = roc_mean_vector
            entry[mode] = {
                "macro_pr_auc": float(np.nanmean(ap_mean_vector)),
                "macro_roc_auc": float(np.nanmean(roc_mean_vector)),
                "macro_pr_drop_from_base": float(np.nanmean(base_ap - ap_mean_vector)),
                "macro_roc_drop_from_base": float(np.nanmean(base_roc - roc_mean_vector)),
                "n_repeats": len(group),
            }
        curve[f"{ratio:.2f}"] = entry

    paired: dict[str, Any] = {}
    for ratio in runner.ratios:
        paired[f"{ratio:.2f}"] = {
            "random_minus_top_pr": _paired_delta(
                ap_vectors[("random", ratio)], ap_vectors[("top", ratio)], n_boot, seed),
            "random_minus_top_roc": _paired_delta(
                roc_vectors[("random", ratio)], roc_vectors[("top", ratio)], n_boot, seed),
            "base_minus_top_pr": _paired_delta(
                base_ap, ap_vectors[("top", ratio)], n_boot, seed),
            "base_minus_random_pr": _paired_delta(
                base_ap, ap_vectors[("random", ratio)], n_boot, seed),
            "base_minus_bottom_pr": _paired_delta(
                base_ap, ap_vectors[("bottom", ratio)], n_boot, seed),
            "bottom_minus_top_pr": _paired_delta(
                ap_vectors[("bottom", ratio)], ap_vectors[("top", ratio)], n_boot, seed),
        }

    aopc = {
        mode: {
            "macro_pr": float(np.mean([
                np.nanmean(base_ap - ap_vectors[(mode, r)]) for r in runner.ratios])),
            "macro_roc": float(np.mean([
                np.nanmean(base_roc - roc_vectors[(mode, r)]) for r in runner.ratios])),
        }
        for mode in runner.modes
    }

    # main ratio: 0.10 when present, otherwise the one nearest the median
    primary_ratio = 0.10 if 0.10 in runner.ratios else runner.ratios[len(runner.ratios) // 2]
    primary = paired[f"{primary_ratio:.2f}"]["random_minus_top_pr"]
    if primary["ci_lower"] > 0:
        verdict = ("pass -- top masking lowers macro PR significantly more than random "
                   "masking does; the residues the model picked carry the performance.")
    elif primary["ci_upper"] < 0:
        verdict = "reversed -- top masking lowers performance less than random; the selector is wrong."
    else:
        verdict = "indistinguishable -- the CI of the top-minus-random drop includes 0."

    return {
        "base": {
            "macro_pr_auc": base_macro["macro_pr_auc"],
            "macro_roc_auc": base_macro["macro_roc_auc"],
            "macro_pr_floor": base_macro["macro_pr_floor"],
            "n_proteins_scored": base_macro["n_proteins_scored"],
        },
        "ratios": runner.ratios,
        "random_repeats": runner.random_repeats,
        "curve": curve,
        "paired": paired,
        "aopc": aopc,
        "primary_ratio": primary_ratio,
        "verdict": verdict,
        "note": ("The selector optimizes top-vs-random directly through the necessity loss, "
                 "so this metric is partly circular. Report the epitope-label control too."),
    }


# =============================================================================
# 2. tolerant epitope +-window metrics
# =============================================================================

def _dilate(position: np.ndarray, y: np.ndarray, tolerance: int) -> np.ndarray:
    """Widen positive labels by +-tolerance residues in protein coordinates.

    Widening follows **the actual residue position**, not the array index.
    """
    if tolerance <= 0:
        return y.astype(bool)
    low, high = int(position.min()), int(position.max())
    dense = np.zeros(high - low + 1, dtype=bool)
    dense[position - low] = y.astype(bool)
    dilated = dense.copy()
    for shift in range(1, tolerance + 1):
        dilated[shift:] |= dense[:-shift]
        dilated[:-shift] |= dense[shift:]
    return dilated[position - low]


def tolerant_epitope_overlap(
    records: ResidueRecords,
    selection_ratio: float = 0.10,
    tolerances: Sequence[int] = (0, 1, 2, 3),
    n_random: int = 100,
    seed: int = 42,
) -> dict[str, Any]:
    """Whether the selector's top k positions fall within +-t residues of an epitope.

    ``flank_only`` computes on labels with the original positives **subtracted** from
    the widened set: a direct test of the flank hypothesis.
    """
    if records.score is None:
        return {"available": False, "reason": "selector scores were not collected."}

    rng = np.random.default_rng(seed)
    results: dict[str, Any] = {"available": True, "selection_ratio": float(selection_ratio),
                               "tolerances": [int(t) for t in tolerances], "by_tolerance": {}}

    for tolerance in tolerances:
        precision, random_precision, recall = [], [], []
        flank_precision, flank_random = [], []
        for g in range(records.n_proteins):
            sel = records.group == g
            y = records.y[sel]
            position = records.position[sel]
            score = records.score[sel]
            if y.sum() == 0 or y.sum() == y.size:
                continue
            dilated = _dilate(position, y, int(tolerance))
            k = max(1, int(math.ceil(y.size * selection_ratio)))
            top_k = np.argsort(-score, kind="stable")[:k]

            precision.append(float(dilated[top_k].sum()) / k)
            recall.append(float(dilated[top_k].sum()) / max(1, int(dilated.sum())))
            random_precision.append(float(dilated.mean()))

            flank = dilated & ~y.astype(bool)
            if flank.any():
                flank_precision.append(float(flank[top_k].sum()) / k)
                flank_random.append(float(flank.mean()))

        if not precision:
            continue
        precision = np.asarray(precision)
        random_precision = np.asarray(random_precision)
        test = (stats.wilcoxon(precision, random_precision, alternative="greater")
                if not np.allclose(precision, random_precision) else None)

        entry: dict[str, Any] = {
            "n_proteins": int(precision.size),
            "precision_at_k": float(precision.mean()),
            "random_precision_at_k": float(random_precision.mean()),
            "lift_over_random": float(precision.mean() / max(random_precision.mean(), 1e-9)),
            "recall_at_k": float(np.mean(recall)),
            "wilcoxon_pvalue_greater": float(test.pvalue) if test is not None else 1.0,
        }
        if flank_precision:
            fp = np.asarray(flank_precision)
            fr = np.asarray(flank_random)
            flank_test = (stats.wilcoxon(fp, fr, alternative="greater")
                          if not np.allclose(fp, fr) else None)
            entry["flank_only"] = {
                "n_proteins": int(fp.size),
                "precision_at_k": float(fp.mean()),
                "random_precision_at_k": float(fr.mean()),
                "lift_over_random": float(fp.mean() / max(fr.mean(), 1e-9)),
                "wilcoxon_pvalue_greater": float(flank_test.pvalue) if flank_test is not None else 1.0,
            }
        results["by_tolerance"][str(int(tolerance))] = entry

    base = results["by_tolerance"].get("0", {})
    widest = results["by_tolerance"].get(str(int(max(tolerances))), {})
    base_lift = base.get("lift_over_random", float("nan"))
    wide_lift = widest.get("lift_over_random", float("nan"))
    flank_lift = widest.get("flank_only", {}).get("lift_over_random", float("nan"))
    if np.isfinite(base_lift) and base_lift > 1.0:
        verdict = "the selector points at epitope residues themselves."
    elif np.isfinite(wide_lift) and wide_lift > 1.0:
        verdict = ("the selector points near the epitope but not at it -- supports the flank "
                   "hypothesis; check the flank_only lift as well.")
    elif np.isfinite(flank_lift) and flank_lift > 1.0:
        verdict = "below random on the widened labels but above it on the flanks alone -- read with care."
    else:
        verdict = ("no tolerance window beats random. The selector's positions are unrelated "
                   "to the epitope or avoid it systematically; no plausibility claim holds.")
    results["verdict"] = verdict
    return results


# =============================================================================
# 3. record dump -- so post-hoc diagnostics need no further test pass
# =============================================================================

def save_records_npz(records: ResidueRecords, path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        protein_id=records.protein_id.astype("U"),
        position=records.position,
        y=records.y,
        prob=records.prob,
        score=records.score if records.score is not None else np.zeros(0),
        group=records.group,
        n_proteins=np.asarray([records.n_proteins]),
        n_duplicates_merged=np.asarray([records.n_duplicates_merged]),
        has_score=np.asarray([records.score is not None]),
    )


def load_records_npz(path: Path | str) -> ResidueRecords:
    data = np.load(Path(path), allow_pickle=False)
    return ResidueRecords(
        protein_id=data["protein_id"],
        position=data["position"],
        y=data["y"],
        prob=data["prob"],
        score=data["score"] if bool(data["has_score"][0]) else None,
        group=data["group"],
        n_proteins=int(data["n_proteins"][0]),
        n_duplicates_merged=int(data["n_duplicates_merged"][0]),
    )


# =============================================================================
# CLI
# =============================================================================

def _selfcheck() -> int:
    """Check the tolerance metric and the curve summary on synthetic data."""
    rng = np.random.default_rng(0)
    n_proteins, length = 40, 200
    protein_id, position, y, score, group = [], [], [], [], []
    for g in range(n_proteins):
        labels = np.zeros(length, dtype=np.int64)
        for centre in rng.choice(np.arange(10, length - 10), size=4, replace=False):
            labels[centre - 2: centre + 3] = 1
        # push the selector onto the 2 residues beside each positive: a synthetic flank case
        flank = np.zeros(length)
        idx = np.flatnonzero(labels)
        for i in idx:
            for d in (-3, 3):
                j = i + d
                if 0 <= j < length and labels[j] == 0:
                    flank[j] = 1.0
        s = flank * 10.0 + rng.normal(0, 0.1, size=length)
        protein_id.append(np.full(length, f"P{g}"))
        position.append(np.arange(length))
        y.append(labels)
        score.append(s)
        group.append(np.full(length, g))

    records = ResidueRecords(
        protein_id=np.concatenate(protein_id), position=np.concatenate(position),
        y=np.concatenate(y), prob=rng.random(n_proteins * length),
        score=np.concatenate(score), group=np.concatenate(group),
        n_proteins=n_proteins, n_duplicates_merged=0,
    )
    result = tolerant_epitope_overlap(records, selection_ratio=0.10, tolerances=(0, 1, 2, 3, 4))
    print("=== tolerant_epitope_overlap self-check ===")
    print("design: the selector picks only positions exactly +-3 from an epitope.")
    print("expected: lift near 0 for tolerance 0-2, well above 1 from tolerance 3\n")
    for tolerance, entry in result["by_tolerance"].items():
        flank = entry.get("flank_only", {})
        print(f"  ±{tolerance}  lift {entry['lift_over_random']:6.3f}  "
              f"prec {entry['precision_at_k']:.4f} vs random {entry['random_precision_at_k']:.4f}"
              f"   | flank_only lift {flank.get('lift_over_random', float('nan')):6.3f}")
    print(f"\n  verdict: {result['verdict']}")

    lifts = [result["by_tolerance"][t]["lift_over_random"] for t in ("0", "1", "2", "3")]
    assert lifts[0] < 0.5, f"lift at tolerance 0 should be low but is {lifts[0]}"
    assert lifts[3] > 2.0, f"lift at tolerance 3 should be large but is {lifts[3]}"

    print("\n=== _dilate self-check ===")
    pos = np.array([10, 11, 12, 13, 14, 15])
    lab = np.array([0, 0, 1, 0, 0, 0])
    for t in (0, 1, 2):
        print(f"  tolerance {t}: {_dilate(pos, lab, t).astype(int).tolist()}")
    assert _dilate(pos, lab, 1).astype(int).tolist() == [0, 1, 1, 1, 0, 0]
    assert _dilate(pos, lab, 2).astype(int).tolist() == [1, 1, 1, 1, 1, 0]

    # a gap in the positions must still widen by coordinate, not by index
    pos_gap = np.array([10, 11, 50, 51])
    lab_gap = np.array([0, 1, 0, 0])
    assert _dilate(pos_gap, lab_gap, 1).astype(int).tolist() == [1, 1, 0, 0], "coordinate widening failed"
    print("  widened by position rather than index even across a gap")

    print("\n=== _paired_delta self-check ===")
    reference = np.full(50, 0.40)
    treatment = np.full(50, 0.25) + rng.normal(0, 0.02, size=50)
    delta = _paired_delta(reference, treatment, n_boot=2000, seed=1)
    print(f"  delta {delta['delta']:+.4f}  CI [{delta['ci_lower']:+.4f}, {delta['ci_upper']:+.4f}]  "
          f"p={delta['p_two_sided']:.3g}")
    assert delta["ci_lower"] > 0

    print("\nall self-checks passed.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="masking curves and tolerant epitope metrics")
    sub = parser.add_subparsers(dest="command", required=True)

    tol = sub.add_parser("tolerance", help="recompute epitope +-window from a stored npz (no GPU)")
    tol.add_argument("--npz", type=Path, required=True)
    tol.add_argument("--selection-ratio", type=float, default=0.10)
    tol.add_argument("--tolerances", default="0,1,2,3,4")
    tol.add_argument("--out", type=Path, default=None)

    sub.add_parser("selfcheck", help="self-check on synthetic data")

    args = parser.parse_args()
    if args.command == "selfcheck":
        return _selfcheck()

    records = load_records_npz(args.npz)
    tolerances = [int(v) for v in str(args.tolerances).split(",") if v.strip()]
    result = tolerant_epitope_overlap(records, args.selection_ratio, tolerances)
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"written: {args.out}")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
