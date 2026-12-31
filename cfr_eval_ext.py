#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""cfr_eval_ext.py — CF-RationalePLM 평가 확장 모듈 (원본 파일 최소 수정용).

원본 evaluation.py / test.py / train_val.py / input.py 의 동작을 바꾸지 않고,
아래 네 가지를 추가한다.

1. 단백질 단위 macro 지표
   현재 residue 지표는 test 전체 residue를 한 통에 넣고 계산한다(pooled). pooled는
   "단백질끼리의 순위"와 "한 단백질 안에서 epitope 찾기"를 섞는데, 태스크는 후자다.
   사전 감사에서 단백질 안에서 상수인 length-only 점수가 IEDB pooled ROC 0.767을 냈다
   (BiG-Net 0.781의 95%). macro는 그 성분을 정의상 제거한다.

2. chunk 겹침 중복 제거
   residue 태스크는 step = max_residues - chunk_overlap 으로 슬라이딩하므로 겹치는
   구간이 두 chunk에 모두 들어가고 평가에서 두 번 집계된다. 여기서는 (단백질, 절대위치)
   기준으로 확률을 평균해 단백질 좌표로 복원한다.

3. 단백질 단위 clustered bootstrap
   한 단백질 안의 residue는 강하게 상관된다. residue 단위 재표집은 정밀도를 과대평가한다.

4. rationale 의 독립 검증
   selector 는 necessity loss 로 "top 변화 - random 변화"를 최대화하도록 학습되고,
   test 는 같은 양을 보고한다. 즉 학습 목적함수를 그대로 평가지표로 쓰는 구조다.
   IEDB / PDB / liberis 는 residue ground truth 가 있으므로, 선택된 위치가 실제
   epitope 와 얼마나 겹치는지를 재면 모델과 독립적인 검증이 된다.

사용 예 (파이프라인 밖, 모델 없이 baseline 만):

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

# 원본 sample_id 규칙: f"{원본ID}__{start}_{end}"  (train_val.SequenceTaskDataset)
CHUNK_RE = re.compile(r"^(?P<parent>.+)__(?P<start>\d+)_(?P<end>\d+)$")

__all__ = [
    "ResidueCollector", "ResidueRecords", "parse_chunk_id",
    "macro_scores", "cluster_bootstrap_ci", "paired_cluster_bootstrap",
    "extended_residue_metrics", "length_only_diagnostic",
    "rationale_epitope_overlap", "summarize_extended_seeds",
    "positive_drops", "summarize_positive_faithfulness", "DROP_MODES",
]


# =============================================================================
# 공통 헬퍼
# =============================================================================

def _np(value: Any) -> np.ndarray:
    """torch.Tensor / numpy / list 를 모두 numpy 로."""
    if value is None:
        return None  # type: ignore[return-value]
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def parse_chunk_id(sample_id: str) -> tuple[str, int]:
    """'Protein 2464__894_1916' -> ('Protein 2464', 894).

    chunk 접미사가 없으면 (원본ID, 0). '__truncated_1022' 같은 비-chunk 접미사도
    원본 ID 로 되돌린다.
    """
    text = str(sample_id)
    match = CHUNK_RE.match(text)
    if match:
        return match.group("parent"), int(match.group("start"))
    if "__" in text:
        return text.split("__", 1)[0], 0
    return text, 0


# =============================================================================
# residue 레코드 수집 (chunk 겹침 제거 + 단백질 id 복원)
# =============================================================================

@dataclass
class ResidueRecords:
    """단백질 좌표로 복원된 residue 단위 예측."""

    protein_id: np.ndarray          # (N,) str
    position: np.ndarray            # (N,) int, 단백질 내 절대 residue 인덱스
    y: np.ndarray                   # (N,) int, 0/1
    prob: np.ndarray                # (N,) float, P(positive)
    score: np.ndarray | None        # (N,) float, selector rationale score (있으면)
    group: np.ndarray               # (N,) int, 단백질 인덱스
    n_proteins: int
    n_duplicates_merged: int        # chunk 겹침으로 평균된 residue 수

    def per_protein(self) -> list[np.ndarray]:
        return [np.flatnonzero(self.group == g) for g in range(self.n_proteins)]


class ResidueCollector:
    """배치 루프 안에서 한 줄로 호출해 residue 레코드를 모은다.

    원본 코드의 ``residue_actual`` / ``residue_probability`` 누적을 대체하지 않고
    **추가로** 붙이면 된다(원본 pooled 지표는 그대로 유지).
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
        """한 배치 분량을 누적.

        Parameters
        ----------
        raw_batch : collator 가 만든 배치 (``sample_ids`` 필요)
        targets : (B, T) 라벨, IGNORE_INDEX 포함 가능
        probability : (B, T, C) softmax 또는 (B, T) 양성확률
        valid_mask : (B, T) bool — 원본 코드의
            ``batch["valid_mask"] & batch["targets"].ne(IGNORE_INDEX)``
        scores : (B, T) selector rationale score (선택)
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
        # 토큰 0 은 BOS. residue 위치 = 토큰 위치 - 1, 절대 위치 = chunk_start + 그 값.
        self._pid.append(parents[rows])
        self._pos.append(starts[rows] + tokens - 1)
        self._y.append(target_array[valid].astype(np.int64))
        self._prob.append(prob_array[valid].astype(np.float64))

        if scores is None:
            self._has_score = False
        elif self._has_score:
            self._score.append(_np(scores)[valid].astype(np.float64))

    def finalize(self) -> ResidueRecords:
        """chunk 겹침을 평균해 단백질 좌표의 유일한 residue 집합을 만든다."""
        if not self._pid:
            raise ValueError("수집된 residue 가 없습니다.")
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
        y_first[inverse] = y                      # 겹침 구간의 라벨은 동일하므로 대표값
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
# macro 지표 + 단백질 단위 bootstrap
# =============================================================================

def _per_protein(y: np.ndarray, value: np.ndarray, group: np.ndarray,
                 fn) -> tuple[np.ndarray, np.ndarray]:
    """단백질별 지표와 '두 클래스가 모두 있는가' 마스크."""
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
    """단백질별로 계산해 평균한 지표.

    length-only 처럼 단백질 안에서 상수인 점수는 macro_roc_auc 가 정의상 0.5 가 된다.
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
    """단백질을 재표집하는 percentile CI.

    macro 계열은 단백질별 값의 평균이므로 그 벡터를 직접 재표집한다(정확·고속).
    pooled 계열은 매 draw 마다 residue 를 다시 모아 계산한다.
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
    """같은 test residue 에 대한 두 모델의 차이. 두 CI 가 겹치는지 보는 것보다 훨씬 민감하다."""
    rng = np.random.default_rng(seed)
    n_groups = int(group.max()) + 1 if group.size else 0
    alpha = 1.0 - confidence

    if not metric.startswith("macro_"):
        raise ValueError("paired 비교는 macro 지표에 대해 정의되어 있습니다.")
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
        "verdict": "A>B" if lower > 0 else "B>A" if upper < 0 else "구별되지 않음",
    }


def extended_residue_metrics(records: ResidueRecords, threshold: float | None = None,
                             n_boot: int = 1000, seed: int = 42) -> dict[str, Any]:
    """원본 metrics dict 에 merge 할 확장 지표."""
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
# length-only 진단 baseline
# =============================================================================

def length_only_diagnostic(train_frame, records: ResidueRecords,
                           n_bins: int = 20) -> dict[str, Any]:
    """단백질 길이만 쓰고 단백질 안에서는 상수인 점수.

    어떤 residue 가 양성인지에 대한 정보가 정의상 0 이므로 macro_roc_auc 는 0.5 다.
    그런데도 pooled 가 높게 나오면, pooled 지표가 residue 국소화를 재고 있지 않다는 뜻이다.

    train_frame : input.load_dataset_split(..., parse=True) 의 train DataFrame
                  ('sequence', 'target' 컬럼 필요)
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
        "baseline": "length_only (단백질 내 상수)",
        "pooled_roc_auc": float(roc_auc_score(records.y, prob)),
        "pooled_pr_auc": float(average_precision_score(records.y, prob)),
        "macro_roc_auc": macro["macro_roc_auc"],
        "macro_pr_auc": macro["macro_pr_auc"],
        "macro_pr_floor": macro["macro_pr_floor"],
        "note": "macro_roc_auc 가 0.5 인 것은 정의상 그렇다. pooled 와의 격차가 곧 길이 성분이다.",
    }


# =============================================================================
# rationale 의 독립 검증 — 실제 epitope 라벨과의 겹침
# =============================================================================

def rationale_epitope_overlap(records: ResidueRecords, selection_ratio: float = 0.10,
                              n_random: int = 100, seed: int = 42) -> dict[str, Any]:
    """selector 가 고른 위치가 실제 epitope 와 겹치는가.

    necessity loss 로 학습된 top-vs-random drop 과 달리, 이 지표는 모델이 최적화하지
    않은 외부 정답(epitope 라벨)을 쓰므로 순환 논증이 되지 않는다.

    records.score 가 있어야 한다(원본 branches[0]["scores"] 를 collector 에 함께 전달).
    """
    if records.score is None:
        return {"available": False,
                "reason": "selector score 가 수집되지 않았습니다. "
                          "collector.add(..., scores=original['branches'][0]['scores']) 필요."}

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
        return {"available": False, "reason": "두 클래스를 모두 가진 단백질이 없습니다."}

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
        "interpretation": "precision@k 가 random 보다 유의하게 크면, selector 가 고른 위치가 "
                          "실제 기능 residue 와 일치한다는 뜻이다. 이 지표는 학습 목적함수와 "
                          "무관하므로 top-vs-random drop 의 순환성을 보완한다.",
    }


# =============================================================================
# 불균형 residue 태스크용 faithfulness drop
# =============================================================================

DROP_MODES = ("positive_only", "pos_prob_all", "abs_change")

_DROP_DOC = {
    "positive_only":
        "실제 epitope residue 에 한정한 P(양성) 하락. "
        "'모델이 의존하던 증거를 실제로 지웠는가'를 직접 잰다. 주 지표.",
    "pos_prob_all":
        "모든 residue 의 P(양성) 하락. 부호가 라벨에 묶이지 않는다.",
    "abs_change":
        "모든 residue 의 |P(양성) 변화| 평균. 라벨과 무관한 변화량이라 "
        "클래스 불균형에 영향받지 않는다. 가장 견고한 대조군.",
}


def _positive_probability(output: Any) -> np.ndarray:
    array = _np(output)
    if array.ndim == 3:
        return array[..., 1] if array.shape[-1] == 2 else array.max(-1)
    return array


def positive_drops(original_output: Any, perturbed_output: Any, targets: Any,
                   valid_mask: Any, ignore_index: int = -100) -> dict[str, np.ndarray]:
    """chunk 단위 drop 을 세 가지 정의로 동시에 계산.

    원본 ``test.residue_sample_drop`` 은 **모든 residue 의 true-class 확률**을 평균한다.
    IEDB 는 양성이 2.2% 라 그 값의 97.8% 가 P(음성) 이고, rationale 을 지워 모델이
    "epitope 아님" 쪽으로 더 확신하면 다수인 음성 residue 의 true-class 확률이 올라가
    **drop 의 부호가 뒤집힌다.** PDB 는 양성이 7.9% 라 뒤집히지 않았다.
    태스크 특성이 아니라 지표 정의 문제이므로 여기서 라벨 불균형에 둔감한 정의를 쓴다.

    Returns
    -------
    {mode: (B,) float array}  — 유효 residue 가 없는 행은 NaN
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
    """세 정의 각각에 대해 원본 ``evaluation.faithfulness_metrics`` 를 그대로 적용.

    통계 처리를 원본과 동일하게 유지해야 기존 ``faithfulness.json`` 과 나란히 읽을 수 있다.
    """
    from evaluation import faithfulness_metrics  # 지연 import (CLI 단독 실행 대비)

    result: dict[str, Any] = {
        "drop_definitions": _DROP_DOC,
        "note": "원본 faithfulness.json 은 모든 residue 의 true-class 확률 하락을 쓴다. "
                "클래스 불균형이 큰 태스크에서는 그 정의의 부호가 뒤집힐 수 있어 "
                "여기서 세 가지 대안 정의를 함께 보고한다.",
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
                                     "skipped": "유효 표본 부족"}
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
        "미판정" if lower is None else
        "통과 — top 이 random 보다 유의하게 크다" if lower > 0 else
        "실패 — top 이 random 보다 크지 않다"
    )
    return result


# =============================================================================
# seed 집계 (원본 summarize_seed_results 와 같은 형식)
# =============================================================================

def summarize_extended_seeds(rows: Sequence[Mapping[str, Any]],
                             seeds: Sequence[int],
                             confidence: float = 0.95) -> dict[str, Any]:
    """확장 지표들의 seed 평균 / SD / Student-t CI."""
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
# CLI — 모델 없이 length-only / 값싼 baseline 만 계산
# =============================================================================

def _cheap_baseline(dataset: str, data_root: Path, n_bins: int, seed: int) -> dict[str, Any]:
    """모델을 전혀 쓰지 않고 length-only 와 위치+window 로지스틱 회귀를 계산."""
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
        "baseline": "위치 + 아미노산 ±7 window 로지스틱 회귀",
        "pooled_roc_auc": float(roc_auc_score(test_records.y, prob)),
        "pooled_pr_auc": float(average_precision_score(test_records.y, prob)),
        "macro_roc_auc": macro["macro_roc_auc"], "macro_pr_auc": macro["macro_pr_auc"],
        "macro_pr_floor": macro["macro_pr_floor"],
    }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="CF-RationalePLM 평가 확장 모듈")
    sub = parser.add_subparsers(dest="command", required=True)
    baseline = sub.add_parser("baseline", help="모델 없이 값싼 baseline 계산")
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
            print(f"\n저장: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
