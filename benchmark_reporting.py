"""Screenshot-matched reporting. Raw evaluation metrics always keep original units.

Percent scaling applies only to the exported value (and SD/CI), never predictions,
checkpoint selection, or raw JSON keys such as accuracy/roc_auc/pr_auc.
"""
import argparse
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

# dataset: display label, metric label, raw evaluation key, display multiplier
BENCHMARK_SPECS = {
    'fluorescence': ('Fluorescence', "Spearman's", 'spearman', 1),
    'Stability': ('Stability', "Spearman's", 'spearman', 1),
    'Betalactamase': ('Beta lactamase', "Spearman's", 'spearman', 1),
    'Solubility': ('Solubility', 'PR-AUC', 'pr_auc', 100),
    'IEDB': ('IEDB', 'ROC-AUC', 'roc_auc', 100),
    'PDB': ('PDB', 'ROC-AUC', 'roc_auc', 100),
    'liberis': ('SAbDab', 'ROC-AUC', 'roc_auc', 100),
    'subcellular': ('Subcellular', 'ACC', 'accuracy', 100),
    'BinarySubcellular': ('Binary', 'PR-AUC', 'pr_auc', 100),
    'PPIAffinity': ('PPI Affinity', 'R2', 'r2', 1),
    'YeastPPI': ('Yeast PPI', 'PR-AUC', 'pr_auc', 100),
    'HumanPPI': ('Human PPI', 'PR-AUC', 'pr_auc', 100),
    'tap': ('TAP', 'MAE', 'mean_mae', 1),
    'chen': ('Chen', 'MAE', 'mae', 1),
    'Crispr': ('CRISPR', 'MAE', 'mae', 1),
    'secondary_structure': ('Secondary structure', 'ACC', 'accuracy', 1),
    'Fold': ('Fold', 'ACC', 'accuracy', 1),
}


def benchmark_row(dataset, metrics, *, seed=None, stage='test', masking=False):
    label, metric, raw_key, scale = BENCHMARK_SPECS[dataset]
    key = raw_key
    if masking:
        key = {'pr_auc': 'average_precision', 'mean_mae': 'mae'}.get(key, key)
        if dataset in {'IEDB', 'PDB', 'liberis', 'secondary_structure'}:
            key = 'pooled_' + key
    if key not in metrics:
        raise KeyError(f'{dataset}: missing raw metric {key!r}; no substitution permitted')
    raw = float(metrics[key])
    if not math.isfinite(raw):
        raise ValueError(f'{dataset}: nonfinite {key}; inspect labels/predictions')
    return dict(dataset=dataset, display_name=label, metric=metric,
                raw_metric_key=key, raw_value=raw, multiplier=scale,
                unit='percent' if scale == 100 else ('fraction' if metric == 'ACC' else 'raw'),
                value=raw * scale, higher_is_better=metric != 'MAE',
                seed=seed, stage=stage,
                aggregation=('pooled_valid_residue_occurrences' if dataset in {'IEDB','PDB','liberis','secondary_structure'} else
                             'mean_over_targets' if dataset == 'tap' else 'sample_level') if not masking else
                            ('pooled_unique_parent_residues' if dataset in {'IEDB','PDB','liberis','secondary_structure'} else 'sample_level'))


def save_benchmark_table(rows, path):
    """Write per-seed table and a separate mean/SD/CI table in screenshot units.

    MASK rows retain condition/repeat identities; they are not independent seeds.
    A single seed has no estimated SD or CI. CIs are unbounded Student-t CIs.
    """
    path = Path(path)
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError('No benchmark rows')
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    if 'condition' in frame:
        return
    summary = []
    for (dataset, stage), group in frame.groupby(['dataset', 'stage'], sort=False):
        if group.seed.duplicated().any():
            raise ValueError(f'Duplicate seed for {dataset}/{stage}')
        values = group.value.to_numpy(float)
        n = len(values); mean = float(values.mean())
        sd = float(values.std(ddof=1)) if n > 1 else None
        half = float(stats.t.ppf(0.975, n-1)*sd/math.sqrt(n)) if n > 1 else None
        first = group.iloc[0]
        summary.append(dict(dataset=dataset, display_name=first.display_name, stage=stage,
                            metric=first.metric, unit=first.unit, multiplier=int(first.multiplier),
                            n_seeds=n, seeds=','.join(str(x) for x in group.seed),
                            mean=mean, sd=sd, ci_lower=mean-half if half is not None else None,
                            ci_upper=mean+half if half is not None else None,
                            formatted=f'{mean:.6g} ± {sd:.6g}' if sd is not None else f'{mean:.6g} (single seed)'))
    pd.DataFrame(summary).to_csv(path.with_name(path.stem + '_summary.csv'), index=False)


def main():
    p = argparse.ArgumentParser(description='Export existing test_metrics.json files in screenshot units. CPU only; no retraining or checkpoint changes.')
    p.add_argument('--results-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--datasets', default='all')
    p.add_argument('--seeds', default='all')
    a = p.parse_args()
    wanted = set(BENCHMARK_SPECS) if a.datasets == 'all' else set(a.datasets.split(','))
    if wanted - set(BENCHMARK_SPECS): p.error('Unknown dataset')
    seeds = None if a.seeds == 'all' else {int(x) for x in a.seeds.split(',')}
    if a.output.exists() or a.output.with_name(a.output.stem+'_summary.csv').exists():
        p.error('Output already exists; choose a new output path')
    rows = []; seen = set()
    for path in sorted(a.results_root.rglob('test_metrics.json')):
        names = set(path.relative_to(a.results_root).parts) & wanted
        if not names and a.results_root.name in wanted: names = {a.results_root.name}
        if len(names) != 1: continue
        dataset = names.pop(); metrics = json.loads(path.read_text())
        seed = metrics.get('seed')
        if seed is None:
            candidates = [x for x in path.parts if x.startswith('seed_') and x[5:].isdigit()]
            if len(candidates) != 1: raise ValueError(f'Missing/ambiguous seed: {path}')
            seed = int(candidates[0][5:])
        seed = int(seed)
        if seeds is not None and seed not in seeds: continue
        if (dataset, seed) in seen: raise ValueError(f'Multiple result files for {dataset}/seed_{seed}; narrow results-root')
        seen.add((dataset,seed))
        row = benchmark_row(dataset, metrics, seed=seed)
        row.update(source=str(path.resolve()), checkpoint_best_epoch=metrics.get('checkpoint_best_epoch'),
                   note='Existing checkpoint preserved; export does not reselect MAE-optimal checkpoint.')
        rows.append(row)
    if not rows: p.error('No matching test_metrics.json files')
    if a.datasets != 'all' and wanted - {r['dataset'] for r in rows}:
        p.error('Missing requested datasets: '+str(wanted - {r['dataset'] for r in rows}))
    if seeds is not None:
        missing = {(d,s) for d in {r['dataset'] for r in rows} for s in seeds} - seen
        if missing: p.error('Missing requested dataset/seed pairs: '+str(sorted(missing)))
    save_benchmark_table(rows, a.output)
    print(f'Saved {len(rows)} result rows: {a.output}')
    print('Datasets included: '+', '.join(r['dataset'] for r in rows))


if __name__ == '__main__':
    main()
