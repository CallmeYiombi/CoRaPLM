#!/usr/bin/env python3
"""externaldata/ 의 백본 3종 대조군과 CF-RationalePLM 을 과제별로 맞비교한다 (4~5절용).

externaldata/ 는 정원쌤·준쌤이 돌린 백본 비교 실험 결과다(2026-12-02 수령).
원본 실행 폴더는 `/home/genetics/junkim/lab_1/outputs_plm_compare/`,
스크립트는 같은 폴더의 `train_val_plm_compare.py` + `test_plm_compare.py` 다.

대조군 모델은 **백본 + 공용 MLP head** 뿐이다(`PLMTaskModel`):
  - 서열 과제는 masked mean pooling, 잔기 과제는 토큰별 head
  - local adapter, selector, hybrid pooling, 반사실 경로 **없음**
따라서 이 비교의 격차는 rationale 모듈 단독 기여가 아니라
**구조(adapter·hybrid pooling 포함) + 학습 방식 전체**의 차이다. 5절에 그대로 쓴다.

학습 설정도 완전히 맞춰져 있지는 않다(대조군 / 우리):
  epoch 50 / 100,  batch 8 (누적 없음) / 16×4,  backbone lr 2e-5 / 1e-5,
  head lr 2e-4 / 1e-4,  patience 10 / 10,  max 1022 잔기·겹침 128 (같음)

IEDB 보정: 대조군은 청크 겹침을 단백질 좌표로 중복 제거해서 채점하지만
(`aggregate_chunk_predictions`, n=415450), 우리 pooled 경로는 중복을 남긴다
(n=439386, 인계 문서 C-3). 그래서 우리 쪽 잔기 과제는 `test_metrics.json` 의
`ext_pooled_*`(중복 제거)를 쓴다. PDB·liberis 는 중복이 0이라 값이 같다.

사용:
    python3 agg_backbone_compare.py              # 표 출력 + backbone_compare.csv 저장
"""
from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXT = HERE / "externaldata"
OUT = HERE / "backbone_compare.csv"

# (지표 키, 높을수록 좋은가) — status.py 의 TASKS 와 같게 맞춘다
TASKS: dict[str, tuple[str, bool]] = {
    "Betalactamase": ("spearman", True),
    "Stability": ("spearman", True),
    "fluorescence": ("spearman", True),
    "Solubility": ("pr_auc", True),
    "IEDB": ("roc_auc", True),
    "PDB": ("roc_auc", True),
    "liberis": ("roc_auc", True),
    "subcellular": ("accuracy", True),
    "BinarySubcellular": ("pr_auc", True),
    "PPIAffinity": ("r2", True),
    "YeastPPI": ("pr_auc", True),
    "HumanPPI": ("pr_auc", True),
    "tap": ("mean_mae", False),
    "chen": ("mae", False),
    "Crispr": ("mae", False),
    "secondary_structure": ("accuracy", True),
    "Fold": ("accuracy", True),
}
# 우리 쪽 실행 폴더 — agg.py 의 TASK_DIR 과 같아야 한다
TASK_DIR = {
    "Betalactamase": "d_base", "Stability": "d_base", "fluorescence": "df_b16",
    "Solubility": "ds_sw2", "IEDB": "d_base", "PDB": "d_base",
    "liberis": "dl_b16sw2", "subcellular": "d_base", "BinarySubcellular": "d_base",
    "PPIAffinity": "d_base", "YeastPPI": "dy_b16", "HumanPPI": "d_base",
    "tap": "dt_b16sw1", "chen": "dc_lr3_sw6", "Crispr": "d_base",
    "secondary_structure": "d_base", "Fold": "d_base",
}
# 2026-12-30, 검토 2차 의견 5: SAbDab-Liberis 는 **성능 비교에서만** 제외한다.
# 네 모델이 0.9984-0.9999 로 포화돼 있고, 언어모델을 쓰지 않는 +-7 윈도우 로지스틱도
# macro ROC-AUC 0.987 에 이르러 과제가 모델을 변별하지 못한다. 충실성·위치 편향
# 분석과 손실항 절제(표 3)에는 그대로 쓰므로 TASKS 자체는 건드리지 않는다.
# 성능 비교를 만드는 스크립트가 각자 이 집합으로 TASKS 를 걸러 쓴다.
PERF_EXCLUDE = {"liberis"}

BACKBONES = {
    "DPLM-150M": "dplm_150m_test_summary.csv",
    "ESM-2 150M": "esm2_150m_test_summary.csv",
    "ESM-C 300M": "esmc_300m_test_summary.csv",
}
SEEDS = (42, 43, 44)
TCRIT = {1: 12.7062, 2: 4.3027, 3: 3.1824}
# 잔기 과제에서 중복 제거 값을 쓸 키 (pooled 지표만 해당)
DEDUP_KEY = {"roc_auc": "ext_pooled_roc_auc", "pr_auc": "ext_pooled_pr_auc"}


def ci(xs: list[float]) -> tuple[int, float, float, float]:
    """(n, 평균, 표본표준편차, t 기반 95% 반폭). n<2 면 sd/반폭은 nan."""
    n = len(xs)
    mean = sum(xs) / n
    if n < 2:
        return n, mean, float("nan"), float("nan")
    sd = math.sqrt(sum((x - mean) ** 2 for x in xs) / (n - 1))
    return n, mean, sd, TCRIT.get(n - 1, 1.96) * sd / math.sqrt(n)


def load_ours() -> dict[str, dict[int, float]]:
    """{과제: {시드: 값}} — 잔기 과제는 중복 제거 pooled 값을 쓴다."""
    out: dict[str, dict[int, float]] = {}
    for task, (key, _) in TASKS.items():
        folder = TASK_DIR[task]
        for seed in SEEDS:
            path = HERE / folder / task / "cf_rationale" / f"seed_{seed}" / "test" / "test_metrics.json"
            if not path.exists():
                continue
            m = json.loads(path.read_text(encoding="utf-8"))
            value = m.get(key)
            dedup = m.get(DEDUP_KEY.get(key, ""))
            if isinstance(dedup, (int, float)) and m.get("ext_n_duplicates_merged"):
                value = dedup          # 청크 중복 제거판 (IEDB 만 해당)
            if isinstance(value, (int, float)):
                out.setdefault(task, {})[seed] = float(value)
    return out


def load_external() -> dict[tuple[str, str], dict[int, float]]:
    """{(백본, 과제): {시드: 값}} — status 가 ok 인 행만."""
    out: dict[tuple[str, str], dict[int, float]] = {}
    for backbone, filename in BACKBONES.items():
        path = EXT / filename
        if not path.exists():
            raise SystemExit(f"없는 파일: {path}")
        for row in csv.DictReader(path.open(encoding="utf-8")):
            task = row["dataset"]
            if task not in TASKS or row.get("status") != "ok":
                continue
            raw = row.get(TASKS[task][0], "")
            if raw in ("", None):
                continue
            out.setdefault((backbone, task), {})[int(row["seed"])] = float(raw)
    return out


def main() -> None:
    ours, ext = load_ours(), load_external()
    rows = []
    print("=" * 100)
    print(f"{'과제':<20}{'지표':<11}{'CF-RPLM':>9}", end="")
    for b in BACKBONES:
        print(f"{b:>12}", end="")
    print(f"  {'최고 대조군 대비 (짝지은 차이, + = 우위)':<20}")
    print("=" * 100)
    tally: dict[str, int] = {}
    for task, (key, hib) in TASKS.items():
        mine = ours.get(task, {})
        if not mine:
            print(f"{task:<20}(우리 결과 없음)")
            continue
        _, mine_mean, _, _ = ci([mine[s] for s in sorted(mine)])
        line = f"{task:<20}{key:<11}{mine_mean:>9.4f}"
        best, best_name = None, ""
        per_backbone = {}
        for backbone in BACKBONES:
            got = ext.get((backbone, task), {})
            if not got:
                line += f"{'-':>12}"
                continue
            n, mean, sd, _ = ci([got[s] for s in sorted(got)])
            per_backbone[backbone] = (n, mean, sd, got)
            line += f"{mean:>11.4f}{'*' if n < len(SEEDS) else ' '}"
            if best is None or (mean > best if hib else mean < best):
                best, best_name = mean, backbone
        # 최고 대조군과 시드별로 짝지어 비교한다
        verdict, text = "-", "-"
        if best_name:
            got = per_backbone[best_name][3]
            diffs = [(mine[s] - got[s]) if hib else (got[s] - mine[s])
                     for s in SEEDS if s in mine and s in got]
            if diffs:
                n, mean, _, hw = ci(diffs)
                if n < 2:
                    text, verdict = f"{mean:+.4f} (n=1)", "n=1"
                else:
                    text = f"{mean:+.4f} [{mean - hw:+.4f}, {mean + hw:+.4f}]"
                    verdict = "O" if mean - hw > 0 else ("X" if mean + hw < 0 else "~")
                text += f"  vs {best_name}"
        tally[verdict] = tally.get(verdict, 0) + 1
        print(f"{line}  {text}")
        row = {"task": task, "metric": key, "higher_is_better": hib,
               "cfr_n": len(mine), "cfr_mean": round(mine_mean, 6),
               "cfr_seeds": "/".join(f"{mine[s]:.4f}" for s in sorted(mine))}
        for backbone in BACKBONES:
            got = per_backbone.get(backbone)
            tag = backbone.replace(" ", "_")
            if got:
                n, mean, sd, raw = got
                row[f"{tag}_n"] = n
                row[f"{tag}_mean"] = round(mean, 6)
                row[f"{tag}_sd"] = None if n < 2 else round(sd, 6)
                row[f"{tag}_seeds"] = "/".join(f"{raw[s]:.4f}" for s in sorted(raw))
            else:
                row.update({f"{tag}_n": 0, f"{tag}_mean": None,
                            f"{tag}_sd": None, f"{tag}_seeds": ""})
        row["best_external"] = best_name
        row["paired_diff_vs_best"] = text
        row["verdict"] = verdict
        rows.append(row)
    print("-" * 100)
    print("판정(최고 대조군과의 짝지은 차이): "
          + "   ".join(f"{k} {v}" for k, v in sorted(tally.items())))
    print("O = 우위, X = 열위, ~ = 구분 불가 (95% CI 가 0을 걸침), n=1 = 시드 1개라 CI 없음")
    print("* = 그 백본의 시드가 3개 미만 (ESM-C 300M 의 HumanPPI·IEDB: seed 42 만)")
    if rows:
        with OUT.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\n{OUT.name} 저장 완료")


if __name__ == "__main__":
    main()
