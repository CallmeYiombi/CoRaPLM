"""패치 ③ — masking 성능 곡선 + epitope ±window 관용 지표.

`cfr_eval_ext.py` 와 `test.py` 원본을 고치지 않고 **추가로** 붙이는 모듈이다.
같은 디렉터리(`src/`)에 두면 된다.

무엇을 재는가
-------------
1. **masking 성능 곡선** — selector 상위 k% residue 를 counterfactual 로 지운 뒤
   **macro PR / macro ROC 를 다시 계산**한다. 기존 `faithfulness.json` 은 *확률* 하락을
   쟀지만, 여기서는 *성능* 하락을 직접 잰다. top / random / bottom 세 곡선을 함께 낸다.
   "모델이 지목한 residue 가 성능을 떠받치고 있다" 를 성능 축에서 보이는 게 목적이다.

2. **AOPC** — 여러 k 에 걸친 평균 성능 하락. 곡선 전체를 숫자 하나로 요약한다.

3. **epitope ±window 관용 지표** — precision@k 를 계산할 때 실제 epitope 의 ±t residue 를
   양성으로 확장한다. selector 가 epitope *자체* 는 피하면서 그 *측면* 을 고르고 있는지
   판별한다. `flank_only` 는 확장분에서 원래 양성을 뺀 것만 본다 — 측면 가설의 직접 검정.

4. **레코드 덤프** — `y / prob / score / position / protein_id` 를 npz 로 저장한다.
   앞으로 이런 사후 진단은 test 재실행 없이 npz 만으로 끝난다.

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
# 1. masking 성능 곡선 — 배치 루프에서 호출
# =============================================================================

class MaskCurveRunner:
    """여러 masking 비율 × 선택 방식에 대해 residue 예측을 따로 모은다.

    `model.selection_ratio` 를 일시적으로 바꿔가며 `model.counterfactual` 을 호출한다.
    selector 점수 자체는 원본(`original`)에서 한 번만 계산된 것을 그대로 쓰므로,
    비율만 달라지고 **랭킹은 고정**된다. 곡선의 해석이 깨끗해지는 이유다.

    비용: 배치당 counterfactual 호출 수 = len(ratios) × (2 + random_repeats).
    기본값(4비율 × 3반복)이면 20회. 추론만이라 학습 대비 저렴하지만
    IEDB(819 chunk)에서는 시간이 붙으므로 `--mask-curve-random-repeats` 로 조절한다.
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
        """한 배치에 대해 모든 (mode, ratio) 조합의 counterfactual 예측을 누적.

        Parameters
        ----------
        model : CFRationalePLM
        original : `model(batch)` 결과
        raw_batch : collator 원본 배치 (`sample_ids` 필요)
        batch : device 로 옮긴 배치
        valid : `batch["valid_mask"] & batch["targets"].ne(IGNORE_INDEX)`
        to_probability : test.py 의 `output_for_evaluation` 을 부분적용한 것
        seed : 체크포인트 seed. random 대조의 재현성 확보용
        autocast : 인자 없는 컨텍스트 매니저 팩토리
        """
        import torch  # 지연 import — 이 모듈은 numpy 전용으로도 쓰인다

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
    """단백질별 average precision 벡터 (두 클래스가 없으면 NaN)."""
    return macro_scores(records.y, records.prob, records.group)["_per_protein_ap"]


def _roc_vector(records: ResidueRecords) -> np.ndarray:
    return macro_scores(records.y, records.prob, records.group)["_per_protein_roc"]


def _paired_delta(reference: np.ndarray, treatment: np.ndarray,
                  n_boot: int = 2000, seed: int = 42,
                  confidence: float = 0.95) -> dict[str, float]:
    """단백질 재표집으로 (reference − treatment) 의 CI.

    reference = masking 안 한(또는 random) 조건, treatment = top masking 조건.
    delta > 0 이면 treatment 쪽 성능이 더 많이 떨어진 것이다.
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
    """masking 성능 곡선 요약.

    반환 구조
    ---------
    ``base``        masking 없는 원본 macro 지표
    ``curve``       비율별 top/random/bottom 의 macro PR·ROC
    ``paired``      비율별 (random − top), (base − top) 의 단백질 재표집 CI
    ``aopc``        비율 평균 성능 하락
    ``verdict``     주 판정 — 주 비율에서 random 대비 top 하락이 유의한가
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

    # 주 판정 비율: 0.10 이 있으면 그것, 없으면 중앙값에 가장 가까운 비율
    primary_ratio = 0.10 if 0.10 in runner.ratios else runner.ratios[len(runner.ratios) // 2]
    primary = paired[f"{primary_ratio:.2f}"]["random_minus_top_pr"]
    if primary["ci_lower"] > 0:
        verdict = ("통과 — top masking 이 random masking 보다 macro PR 을 유의하게 더 떨어뜨린다. "
                   "모델이 지목한 residue 가 성능을 떠받치고 있다.")
    elif primary["ci_upper"] < 0:
        verdict = "역전 — top masking 이 random 보다 성능을 덜 떨어뜨린다. selector 가 잘못 짚고 있다."
    else:
        verdict = "구별되지 않음 — top 과 random 의 성능 하락 차이가 CI 안에서 0을 포함한다."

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
        "note": ("selector 는 necessity loss 로 top-vs-random 차이를 직접 최적화하므로 이 지표는 "
                 "부분적으로 순환적이다. 학습에 쓰이지 않은 epitope 라벨 대조를 함께 보고할 것."),
    }


# =============================================================================
# 2. epitope ±window 관용 지표
# =============================================================================

def _dilate(position: np.ndarray, y: np.ndarray, tolerance: int) -> np.ndarray:
    """단백질 좌표에서 양성 라벨을 ±tolerance residue 만큼 확장.

    배열 인덱스가 아니라 **실제 residue 위치**를 기준으로 확장한다.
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
    """selector 상위 k 위치가 epitope 의 ±t residue 안에 들어가는가.

    ``flank_only`` 은 확장분에서 원래 양성을 **뺀** 라벨로 계산한다.
    측면 가설(selector 가 epitope 자체는 피하고 그 옆을 고른다)의 직접 검정이다.
    """
    if records.score is None:
        return {"available": False, "reason": "selector score 가 수집되지 않았습니다."}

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
        verdict = "selector 가 epitope residue 자체를 직접 짚는다."
    elif np.isfinite(wide_lift) and wide_lift > 1.0:
        verdict = ("selector 가 epitope 자체는 아니지만 그 근방을 짚는다 — 측면 가설 지지. "
                   "flank_only lift 를 함께 확인할 것.")
    elif np.isfinite(flank_lift) and flank_lift > 1.0:
        verdict = "확장 라벨 전체로는 무작위 이하지만 측면만 보면 무작위 이상 — 해석 주의."
    else:
        verdict = ("어떤 관용창에서도 무작위를 넘지 못한다. selector 위치는 epitope 와 무관하거나 "
                   "체계적으로 회피하고 있다. 설명 타당성 주장은 불가.")
    results["verdict"] = verdict
    return results


# =============================================================================
# 3. 레코드 덤프 — 앞으로 사후 진단은 test 재실행 없이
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
    """합성 데이터로 관용 지표와 곡선 요약 로직을 검증."""
    rng = np.random.default_rng(0)
    n_proteins, length = 40, 200
    protein_id, position, y, score, group = [], [], [], [], []
    for g in range(n_proteins):
        labels = np.zeros(length, dtype=np.int64)
        for centre in rng.choice(np.arange(10, length - 10), size=4, replace=False):
            labels[centre - 2: centre + 3] = 1
        # selector 를 '양성 바로 옆 2 residue' 에 몰아준다 — 측면 가설을 인위적으로 만듦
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
    print("=== tolerant_epitope_overlap 자체검증 ===")
    print("설계: selector 는 epitope 에서 정확히 ±3 떨어진 위치만 고른다.")
    print("기대: tolerance 0~2 는 lift≈0, tolerance 3 이상에서 lift≫1\n")
    for tolerance, entry in result["by_tolerance"].items():
        flank = entry.get("flank_only", {})
        print(f"  ±{tolerance}  lift {entry['lift_over_random']:6.3f}  "
              f"prec {entry['precision_at_k']:.4f} vs random {entry['random_precision_at_k']:.4f}"
              f"   | flank_only lift {flank.get('lift_over_random', float('nan')):6.3f}")
    print(f"\n  판정: {result['verdict']}")

    lifts = [result["by_tolerance"][t]["lift_over_random"] for t in ("0", "1", "2", "3")]
    assert lifts[0] < 0.5, f"tolerance 0 에서 lift 가 낮아야 하는데 {lifts[0]}"
    assert lifts[3] > 2.0, f"tolerance 3 에서 lift 가 커야 하는데 {lifts[3]}"

    print("\n=== _dilate 자체검증 ===")
    pos = np.array([10, 11, 12, 13, 14, 15])
    lab = np.array([0, 0, 1, 0, 0, 0])
    for t in (0, 1, 2):
        print(f"  tolerance {t}: {_dilate(pos, lab, t).astype(int).tolist()}")
    assert _dilate(pos, lab, 1).astype(int).tolist() == [0, 1, 1, 1, 0, 0]
    assert _dilate(pos, lab, 2).astype(int).tolist() == [1, 1, 1, 1, 1, 0]

    # 위치에 구멍이 있어도 인덱스가 아니라 좌표 기준인지
    pos_gap = np.array([10, 11, 50, 51])
    lab_gap = np.array([0, 1, 0, 0])
    assert _dilate(pos_gap, lab_gap, 1).astype(int).tolist() == [1, 1, 0, 0], "좌표 기준 확장 실패"
    print("  좌표에 구멍이 있어도 인덱스가 아닌 위치 기준으로 확장됨 ✓")

    print("\n=== _paired_delta 자체검증 ===")
    reference = np.full(50, 0.40)
    treatment = np.full(50, 0.25) + rng.normal(0, 0.02, size=50)
    delta = _paired_delta(reference, treatment, n_boot=2000, seed=1)
    print(f"  delta {delta['delta']:+.4f}  CI [{delta['ci_lower']:+.4f}, {delta['ci_upper']:+.4f}]  "
          f"p={delta['p_two_sided']:.3g}")
    assert delta["ci_lower"] > 0

    print("\n모든 자체검증 통과.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="패치 ③ — masking 곡선 / epitope 관용 지표")
    sub = parser.add_subparsers(dest="command", required=True)

    tol = sub.add_parser("tolerance", help="저장된 npz 로 epitope ±window 재계산 (GPU 불필요)")
    tol.add_argument("--npz", type=Path, required=True)
    tol.add_argument("--selection-ratio", type=float, default=0.10)
    tol.add_argument("--tolerances", default="0,1,2,3,4")
    tol.add_argument("--out", type=Path, default=None)

    sub.add_parser("selfcheck", help="합성 데이터 자체검증")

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
        print(f"저장: {args.out}")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
