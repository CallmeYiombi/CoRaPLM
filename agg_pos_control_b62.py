"""위치만 쓰는 대조군: selector lift가 '고정 위치 선택'만으로 재현되는지."""
import ast, math, numpy as np, pandas as pd
from scipy import stats

# 2026-12-30: PDB-Jespersen and SAbDab-Liberis go to five seeds; IEDB stays at three
# (five there needs real training, ~58 min a seed, and its estimates are already tight).
TCRIT = {1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764}
SEEDS_BY_TASK = {"liberis": (42, 43, 44, 45, 46),
                 "PDB": (42, 43, 44, 45, 46),
                 "IEDB": (42, 43, 44)}
RUNS = {"liberis": "b62", "PDB": "b62", "IEDB": "b62"}
DATA = "../final_dataset"
NBIN = 20


def topk(v, k):
    return np.argsort(-v, kind="stable")[:k]


def ci(v):
    """자유도를 표본 크기에서 가져온다. 과제마다 시드 수가 다르기 때문."""
    v = np.asarray(v, float)
    m, s = v.mean(), v.std(ddof=1)
    h = TCRIT[len(v) - 1] * s / math.sqrt(len(v))
    return m, s, m - h, m + h


for ds, od in RUNS.items():
    tr = pd.read_csv(f"{DATA}/{ds}/train_{ds}_data.csv")
    # 학습셋 paratope/epitope 위치 사전분포 (절대위치 + 상대구간)
    abs_prior = np.zeros(40000)
    rel_prior = np.zeros(NBIN)
    for seq, lab in zip(tr.X.astype(str), tr.Y):
        idx = np.asarray(ast.literal_eval(lab), int)
        n = len(seq)
        if len(idx) == 0 or n == 0:
            continue
        idx = idx[idx < len(abs_prior)]
        abs_prior[idx] += 1
        rel_prior += np.histogram(idx / n, bins=NBIN, range=(0, 1))[0] / len(idx)

    rows = {key: [] for key in ("sel", "loo_abs", "loo_rel", "train_abs", "train_rel")}
    for sd in SEEDS_BY_TASK[ds]:
        d = np.load(f"{od}/{ds}/cf_rationale/seed_{sd}/test/residue_records.npz",
                    allow_pickle=True)
        y, score, g, pos = d["y"], d["score"], d["group"], d["position"]
        groups = []
        for gi in range(int(d["n_proteins"][0])):
            m = np.where(g == gi)[0]
            yy = y[m]
            npos = int(yy.sum())
            if npos == 0 or npos == yy.size:
                continue
            k = max(1, math.ceil(yy.size * 0.10))
            groups.append((m, yy, k, pos[m], topk(score[m], k)))

        # selector가 뽑은 절대위치/상대구간 누적 (LOO용)
        sel_abs = np.zeros(40000)
        sel_rel = np.zeros(NBIN)
        for m, yy, k, p, a in groups:
            pa = p[a]
            sel_abs[pa[pa < len(sel_abs)]] += 1
            sel_rel += np.histogram(pa / yy.size, bins=NBIN, range=(0, 1))[0] / k

        prec = {key: [] for key in rows}
        rand = []
        rng = np.random.default_rng(sd)
        for m, yy, k, p, a in groups:
            pa = p[a]
            own_abs = np.zeros(40000)
            own_abs[pa[pa < 40000]] += 1
            own_rel = np.histogram(pa / yy.size, bins=NBIN, range=(0, 1))[0] / k
            pc = np.clip(p, 0, 39999)
            rb = np.minimum((p / yy.size * NBIN).astype(int), NBIN - 1)
            cand = {
                "sel": a,
                "loo_abs": topk((sel_abs - own_abs)[pc], k),
                "loo_rel": topk((sel_rel - own_rel)[rb], k),
                "train_abs": topk(abs_prior[pc], k),
                "train_rel": topk(rel_prior[rb], k),
            }
            for key, sel in cand.items():
                prec[key].append(yy[sel].sum() / k)
            rand.append(np.mean([yy[rng.choice(yy.size, k, replace=False)].sum()
                                 for _ in range(100)]) / k)
        base = np.mean(rand)
        for key in rows:
            rows[key].append(np.mean(prec[key]) / base)

    print(f"\n##### {ds}  (단백질 {len(groups)}개, 무작위 기준선 정밀도 {base:.4f})")
    print(f"{'대조군':<34}{'lift 평균':>10}{'sd':>8}{'95% CI':>20}   seeds")
    names = {"sel": "selector (기존 보고값)",
             "loo_abs": "위치만: selector 절대위치 LOO",
             "loo_rel": f"위치만: selector 상대구간({NBIN}) LOO",
             "train_abs": "위치만: 학습셋 라벨 절대위치",
             "train_rel": f"위치만: 학습셋 라벨 상대구간({NBIN})"}
    for key, name in names.items():
        m, s, lo, hi = ci(rows[key])
        seeds = ", ".join(f"{x:.2f}" for x in rows[key])
        print(f"{name:<34}{m:>10.3f}{s:>8.3f}   [{lo:>6.3f}, {hi:>6.3f}]   {seeds}")
    m, s, lo, hi = ci(np.array(rows["sel"]) - np.array(rows["loo_abs"]))
    print(f"{'  selector − 절대위치 LOO':<34}{m:>+10.3f}{s:>8.3f}   [{lo:>+6.3f}, {hi:>+6.3f}]"
          f"   {'selector가 위치 이상을 함' if lo > 0 else '위치만으로 설명됨'}")
