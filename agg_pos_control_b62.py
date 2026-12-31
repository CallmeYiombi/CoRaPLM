"""Position-only controls: whether the selector's lift is reproduced by fixed positions alone."""
import ast, math, numpy as np, pandas as pd
from scipy import stats

# 2026-12-30: PDB-Jespersen and SAbDab-Liberis go to five seeds; IEDB stays at three
# (five there needs real training, ~58 min a seed, and its estimates are already tight).
TCRIT = {1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764}
SEEDS_BY_TASK = {"liberis": (42, 43, 44, 45, 46),
                 "PDB": (42, 43, 44, 45, 46),
                 "IEDB": (42, 43, 44)}
RUNS = {"liberis": "b62", "PDB": "b62", "IEDB": "b62"}
DATA = "final_dataset"
NBIN = 20


def topk(v, k):
    return np.argsort(-v, kind="stable")[:k]


def ci(v):
    """Degrees of freedom come from the sample size; the seed count differs by task."""
    v = np.asarray(v, float)
    m, s = v.mean(), v.std(ddof=1)
    h = TCRIT[len(v) - 1] * s / math.sqrt(len(v))
    return m, s, m - h, m + h


for ds, od in RUNS.items():
    tr = pd.read_csv(f"{DATA}/{ds}/train_{ds}_data.csv")
    # training-set paratope/epitope position prior (absolute position and relative bin)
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

        # accumulate the absolute positions and relative bins the selector picked (for LOO)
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

    print(f"\n##### {ds}  ({len(groups)} proteins, random-baseline precision {base:.4f})")
    print(f"{'Control':<34}{'mean lift':>10}{'sd':>8}{'95% CI':>20}   seeds")
    names = {"sel": "selector (as reported)",
             "loo_abs": "position only: selector absolute position, LOO",
             "loo_rel": f"position only: selector relative bin ({NBIN}), LOO",
             "train_abs": "position only: training-label absolute position",
             "train_rel": f"position only: training-label relative bin ({NBIN})"}
    for key, name in names.items():
        m, s, lo, hi = ci(rows[key])
        seeds = ", ".join(f"{x:.2f}" for x in rows[key])
        print(f"{name:<34}{m:>10.3f}{s:>8.3f}   [{lo:>6.3f}, {hi:>6.3f}]   {seeds}")
    m, s, lo, hi = ci(np.array(rows["sel"]) - np.array(rows["loo_abs"]))
    print(f"{'  selector - absolute-position LOO':<34}{m:>+10.3f}{s:>8.3f}   [{lo:>+6.3f}, {hi:>+6.3f}]"
          f"   {'selector does more than position' if lo > 0 else 'explained by position alone'}")
