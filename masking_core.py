"""CPU-only protocol primitives; no model downloads or label-based ranking."""
import hashlib
import math
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, roc_auc_score,
                             matthews_corrcoef, f1_score, mean_absolute_error, mean_squared_error, r2_score)
from scipy.stats import spearmanr


def stable_seed(*parts):
    return int.from_bytes(hashlib.sha256(repr(parts).encode()).digest()[:8], 'little')


def select_positions(scores, eligible, mode, ratio, seed, sample_id, branch, repeat=0):
    scores, eligible = np.asarray(scores, float), np.asarray(eligible, bool)
    if scores.shape != eligible.shape or scores.ndim != 1:
        raise ValueError('Scores and eligibility must be matching 1D arrays')
    if not 0 < ratio < 1:
        raise ValueError('ratio must be strictly between zero and one')
    idx = np.flatnonzero(eligible)
    if not np.isfinite(scores[idx]).all():
        raise ValueError('Non-finite eligible importance score')
    chosen = np.zeros(len(scores), bool)
    if mode == 'Original' or not len(idx):
        return chosen
    k = min(len(idx), max(1, math.ceil(ratio * len(idx))))
    # Reproducible random tie order, shared by Top/Bottom; avoids N-terminal bias.
    rng = np.random.default_rng(stable_seed(seed, sample_id, branch, 'ties'))
    order = idx[rng.permutation(len(idx))]
    order = order[np.argsort(scores[order], kind='stable')]
    if mode == 'Targeted':
        take = order[-k:]
    elif mode == 'Bottom':
        take = order[:k]
    elif mode == 'Random':
        rng = np.random.default_rng(stable_seed(seed, sample_id, branch, 'random', repeat))
        take = rng.choice(idx, k, replace=False)
    else:
        raise ValueError(mode)
    chosen[take] = True
    return chosen


def merge_chunks(length, chunks):
    """Average overlapping predictions/scores once per parent residue."""
    total = None
    count = np.zeros(length, int)
    for start, values in chunks:
        values = np.asarray(values, float)
        if total is None:
            total = np.zeros((length,) + values.shape[1:], float)
        end = start + len(values)
        if start < 0 or end > length:
            raise ValueError('Chunk outside parent sequence')
        total[start:end] += values
        count[start:end] += 1
    if total is None or np.any(count == 0):
        raise ValueError('Missing parent residue coverage')
    return total / count.reshape((-1,) + (1,) * (total.ndim - 1))


def metric_values(task, actual, output, threshold=None):
    y, p = np.asarray(actual), np.asarray(output)
    if not len(y):
        return {}
    if not np.isfinite(p).all():
        raise ValueError('Non-finite model prediction')
    if 'classification' not in task:
        return {'mae': float(mean_absolute_error(y, p)),
                'rmse': float(np.sqrt(mean_squared_error(y, p))),
                'r2': float(r2_score(y,p)) if len(y)>1 else float('nan'),
                'spearman': float(spearmanr(y, p).statistic) if y.ndim == 1 and len(y)>1 and np.std(y)>0 and np.std(p)>0 else float('nan')}
    binary = 'binary' in task
    if binary:
        if threshold is None:
            raise ValueError('Validation threshold required')
        prob = p[:, 1] if p.ndim == 2 else p
        pred = (prob >= threshold).astype(int)
    else:
        prob, pred = p, p.argmax(-1)
    result = {'accuracy':float(accuracy_score(y, pred)),
              'mcc':float(matthews_corrcoef(y, pred)),
              'f1':float(f1_score(y, pred, average='binary' if binary else 'macro', zero_division=0)),
              'macro_f1':float(f1_score(y, pred, average='macro', zero_division=0))}
    if binary:
        result['roc_auc'] = float(roc_auc_score(y, prob)) if len(np.unique(y))==2 else float('nan')
        # AP has no positive-localization interpretation when no positives exist.
        result['average_precision'] = float(average_precision_score(y, prob)) if np.any(y==1) else float('nan')
    return result


def sample_changes(task, actual, original, perturbed):
    y, o, p = np.asarray(actual), np.asarray(original), np.asarray(perturbed)
    if not len(y):
        return {}
    if 'classification' not in task:
        return {'error_increase':float(np.mean(abs(p-y))-np.mean(abs(o-y))),
                'absolute_prediction_change':float(np.mean(abs(p-o)))}
    if o.ndim == 1:
        o, p = np.stack([1-o,o],-1), np.stack([1-p,p],-1)
    rows = np.arange(len(y))
    ref = o.argmax(-1)
    result = {'true_class_probability_drop':float(np.mean(o[rows,y.astype(int)]-p[rows,y.astype(int)])),
              'original_predicted_class_probability_drop':float(np.mean(o[rows,ref]-p[rows,ref]))}
    if 'binary' in task:
        positive = y==1
        result['positive_class_probability_drop'] = float(np.mean(o[positive,1]-p[positive,1])) if positive.any() else float('nan')
    return result


def overlap_values(selected, labels, valid, tolerance=0):
    selected, labels, valid = np.asarray(selected,bool), np.asarray(labels), np.asarray(valid,bool)
    if not (selected.shape == labels.shape == valid.shape):
        raise ValueError('Annotation and sequence coordinates differ')
    positives = valid & (labels == 1)
    near = np.zeros(len(labels), bool)
    for pos in np.flatnonzero(positives):
        near[max(0,pos-tolerance):min(len(labels),pos+tolerance+1)] = True
    near &= valid
    selected_valid = selected & valid
    hits, k, n = int((selected_valid & near).sum()), int(selected_valid.sum()), int(valid.sum())
    prevalence = float(near.sum()/n) if n else float('nan')
    precision = hits/k if k else float('nan')
    # Recall counts each annotated positive once, even under tolerance.
    recovered = sum(bool(selected_valid[max(0,i-tolerance):i+tolerance+1].any()) for i in np.flatnonzero(positives))
    return {'selected_count':int(selected.sum()), 'selected_annotated_count':k,
            'annotation_coverage':k/int(selected.sum()) if selected.any() else float('nan'),
            'hits':hits, 'precision':precision,
            'recall': recovered/int(positives.sum()) if positives.any() else float('nan'),
            'eligible_positive_fraction':prevalence,
            'lift':precision/prevalence if prevalence>0 else float('nan')}


def paired_bootstrap(differences, seed=42, n_bootstrap=1000):
    x = np.asarray(differences, float)
    x = x[np.isfinite(x)]
    out = {'n_proteins':len(x), 'mean':float(np.mean(x)) if len(x) else float('nan')}
    if len(x)<2:
        return dict(out, ci_lower=float('nan'), ci_upper=float('nan'))
    rng = np.random.default_rng(seed)
    values = [float(rng.choice(x,len(x),replace=True).mean()) for _ in range(n_bootstrap)]
    return dict(out, ci_lower=float(np.quantile(values,.025)), ci_upper=float(np.quantile(values,.975)))
