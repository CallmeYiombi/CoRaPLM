#!/usr/bin/env python3
"""10% actual masking, parent-level coordinates and paired controls.

Use --checkpoint-root for existing v1/base checkpoints. Writes only to a new
--results-dir. No training or checkpoint alteration is performed.
"""
import argparse
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
from benchmark_reporting import benchmark_row, save_benchmark_table
from input import DATASET_CONFIGS, get_dataset_config
from train_val import SequenceCollator, move_batch
from test import build_model, load_checkpoint, make_test_loader, output_for_evaluation, parse_datasets
from mask_forward import masked_prediction
from masking_core import (select_positions, merge_chunks, metric_values, sample_changes,
                          overlap_values, paired_bootstrap)


def clean(value):
    if isinstance(value, dict): return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)): return [clean(x) for x in value]
    if isinstance(value, (np.integer,)): return int(value)
    if isinstance(value, (float,np.floating)): return float(value) if np.isfinite(value) else None
    return value


def write_json(path, value):
    path.write_text(json.dumps(clean(value),ensure_ascii=False,indent=2),encoding='utf-8')


def grouped_records(dataset):
    groups = defaultdict(list)
    seen = set()
    for r in dataset.records:
        sid = str(r['sample_id'])
        if sid in seen: raise ValueError('Duplicate sample_id: '+sid)
        seen.add(sid)
        groups[str(r.get('parent_sample_id',sid))].append(r)
    return groups


def offset(record):
    # IDs are emitted by the unchanged SequenceTaskDataset, not raw file IDs.
    return int(str(record['sample_id']).rsplit('__',1)[1].split('_')[0]) if 'parent_sample_id' in record else 0


def annotation_kind(config):
    if config.name in {'PDB','IEDB'}: return 'epitope'
    if config.name=='liberis': return 'paratope_per_input_config_raw_provenance_unverified'
    if config.name=='secondary_structure': return 'structural_class_not_importance_ground_truth'
    if config.name=='Crispr': return 'nucleotide_no_importance_ground_truth'
    return 'no_residue_importance_annotation'


@torch.inference_mode()
def evaluate(config, checkpoint_path, dest, args, device):
    checkpoint = load_checkpoint(checkpoint_path, device)
    if checkpoint['dataset_name'] != config.name: raise ValueError('Checkpoint dataset mismatch')
    seed = int(checkpoint['seed'])
    if seed != args.current_seed: raise ValueError('Checkpoint seed mismatch')
    tokenizer, model = build_model(checkpoint, config, device)
    if args.score_source=='positive_probability' and config.task_type!='residue_binary_classification':
        raise ValueError('positive_probability supports only residue binary tasks')
    # Reuse the exact v1 parser and deterministic debug sampling.
    _, dataset = make_test_loader(config, tokenizer, args.data_root, args.batch_size, 0,
                                 args.max_residues,args.chunk_overlap,args.max_test_samples)
    groups = grouped_records(dataset)
    collate = SequenceCollator(tokenizer, config, args.max_residues)
    threshold = checkpoint.get('threshold')
    residue_task = config.task_type.startswith('residue_')
    if 'binary' in config.task_type and threshold is None: raise ValueError('Missing validation threshold')
    if args.selection_scope=='labeled' and not residue_task: raise ValueError('labeled scope needs residue labels')
    pair = config.input_type in {'protein_pair','antibody_pair'}
    branches = ['sequence_a','sequence_b'] if pair else ['sequence']
    conditions = [('Original',-1),('Targeted',-1),('Bottom',-1)] + [('Random',r) for r in range(args.random_repeats)]
    all_y, all_p, per_protein = defaultdict(list), defaultdict(list), []
    effects, overlaps = [], []
    dest.mkdir(parents=True,exist_ok=False)
    audit = []
    with gzip.open(dest/'positions.csv.gz','wt',newline='',encoding='utf-8') as fpos, gzip.open(dest/'predictions.csv.gz','wt',newline='',encoding='utf-8') as fpred:
        poswriter = csv.DictWriter(fpos,fieldnames=['sample_id','branch','position_0based','position_1based','residue','score','eligible','annotation_valid','label','condition','repeat','selected'])
        poswriter.writeheader()
        predwriter = csv.DictWriter(fpred,fieldnames=['sample_id','position_0based','condition','repeat','actual_json','prediction_json'])
        predwriter.writeheader()
        for parent, records in tqdm(groups.items(),desc=f'{config.name}:seed{seed}'):
            lengths = {b:max(offset(r)+len(r[b]) for r in records) for b in branches}
            sequences = {b:['']*lengths[b] for b in branches}
            labels = np.full(lengths[branches[0]],-100,int) if residue_task else None
            valid = np.zeros(lengths[branches[0]],bool) if residue_task else None
            for r in records:
                start = offset(r)
                for b in branches: sequences[b][start:start+len(r[b])] = list(r[b])
                if residue_task:
                    end = start+len(r['sequence'])
                    values = np.asarray(r['target'],int)
                    vm = np.asarray(r.get('valid_mask',[1]*len(values)),bool) & (values!=-100)
                    existing = valid[start:end]
                    if np.any(existing & vm & (labels[start:end]!=values)): raise ValueError('Overlapping labels differ')
                    labels[start:end] = values
                    valid[start:end] = vm
            scores_chunks, eligible_chunks = defaultdict(list), defaultdict(list)
            original_parts = []
            # Keep only CPU parent arrays. Recompute each chunk's original
            # branches when needed; avoids caching GPU activations for the dataset.
            for start_i in range(0,len(records),args.batch_size):
                subset = records[start_i:start_i+args.batch_size]
                batch = move_batch(collate(subset),device)
                with torch.autocast('cuda',dtype=torch.bfloat16,enabled=args.amp and device.type=='cuda'):
                    original = model(batch)
                output = output_for_evaluation(model,original['prediction']).cpu().numpy()
                for i,r in enumerate(subset):
                    for j,b in enumerate(branches):
                        branch = original['branches'][j]
                        tokens = torch.nonzero(branch['valid_mask'][i],as_tuple=True)[0]
                        # Strict alignment: existing collator assumes one BOS,
                        # one token per residue and one EOS. Fail if it differs.
                        n = len(r[b])
                        expected = torch.arange(1,n+1,device=device)
                        if not torch.equal(tokens,expected): raise ValueError('Tokenizer is not 1:1 with sequence coordinates')
                        score = branch['scores'][i,tokens].float().cpu().numpy()
                        if args.score_source=='positive_probability': score = output[i,1:n+1,1]
                        scores_chunks[b].append((offset(r),score))
                        eligible_chunks[b].append((offset(r),np.ones(n)))
                    original_parts.append((offset(r),output[i,1:len(r['sequence'])+1]) if residue_task else (0,np.asarray(output[i])))
            score_arrays = {b:merge_chunks(lengths[b],scores_chunks[b]) for b in branches}
            eligibility = {b:merge_chunks(lengths[b],eligible_chunks[b])>0 for b in branches}
            if residue_task and args.selection_scope=='labeled': eligibility['sequence'] &= valid
            selections = {}
            for condition,repeat in conditions:
                selections[condition,repeat] = {b:select_positions(score_arrays[b],eligibility[b],condition,args.ratio,
                                        args.random_seed,parent,b,repeat) for b in branches}
            orig = merge_chunks(lengths['sequence'],original_parts)[valid] if residue_task else np.asarray([original_parts[0][1]])
            y = labels[valid] if residue_task else np.asarray([records[0]['target']])
            for b in branches:
                k = int(selections['Targeted',-1][b].sum())
                audit.append({'sample_id':parent,'branch':b,'input_length':lengths[b],'eligible_count':int(eligibility[b].sum()),
                              'selected_count':k,'actual_ratio':k/int(eligibility[b].sum()) if eligibility[b].any() else None,
                              'score_min':float(score_arrays[b].min()),'score_max':float(score_arrays[b].max()),
                              'unique_scores':len(np.unique(score_arrays[b]))})
                # Original rows hold ALL scores; other rows hold all selected positions.
                for condition,repeat in conditions:
                    selected = selections[condition,repeat][b]
                    positions = np.arange(lengths[b]) if condition=='Original' else np.flatnonzero(selected)
                    for pos in positions:
                        poswriter.writerow(dict(sample_id=parent,branch=b,position_0based=int(pos),position_1based=int(pos)+1,
                             residue=sequences[b][pos],score=float(score_arrays[b][pos]),eligible=int(eligibility[b][pos]),
                             annotation_valid=int(valid[pos]) if residue_task else '',label=int(labels[pos]) if residue_task and valid[pos] else '',
                             condition=condition,repeat=repeat,selected=int(selected[pos])))
            for condition,repeat in conditions:
                key = (condition,repeat)
                if condition=='Original': pred=orig
                else:
                    parts=[]
                    for start_i in range(0,len(records),args.batch_size):
                        subset=records[start_i:start_i+args.batch_size]
                        batch=move_batch(collate(subset),device)
                        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=args.amp and device.type=='cuda'):
                            base={'branches': []}
                            for b in branches:
                                suffix = '' if b=='sequence' else ('_a' if b=='sequence_a' else '_b')
                                ids, attention = batch['input_ids'+suffix], batch['attention_mask'+suffix]
                                base['branches'].append(dict(input_ids=ids, attention_mask=attention, valid_mask=model.residue_mask(ids, attention)))
                            masks=[]
                            for j,b in enumerate(branches):
                                m=torch.zeros_like(base['branches'][j]['valid_mask'])
                                for i,r in enumerate(subset):
                                    local=selections[key][b][offset(r):offset(r)+len(r[b])]
                                    m[i,1:len(local)+1]=torch.as_tensor(local,device=device)
                                masks.append(m)
                            pred_tensor=masked_prediction(model,base,masks)
                        out=output_for_evaluation(model,pred_tensor).cpu().numpy()
                        for i,r in enumerate(subset):
                            parts.append((offset(r),out[i,1:len(r['sequence'])+1]) if residue_task else (0,np.asarray(out[i])))
                    pred=merge_chunks(lengths['sequence'],parts)[valid] if residue_task else np.asarray([parts[0][1]])
                if len(y):
                    all_y[key].append(y);all_p[key].append(pred)
                m=metric_values(config.task_type,y,pred,threshold) if residue_task else {}
                per_protein.append(dict(sample_id=parent,condition=condition,repeat=repeat,**m))
                effects.append(dict(sample_id=parent,condition=condition,repeat=repeat,
                                    **sample_changes(config.task_type,y,orig,pred)))
                if condition=='Original' or args.save_masked_predictions:
                    positions=np.flatnonzero(valid) if residue_task else [-1]
                    for row,pos in enumerate(positions):
                        predwriter.writerow(dict(sample_id=parent,position_0based=int(pos),condition=condition,repeat=repeat,
                                                 actual_json=json.dumps(np.asarray(y[row]).tolist()),prediction_json=json.dumps(np.asarray(pred[row]).tolist())))
                if residue_task and config.name in {'PDB','IEDB','liberis'} and condition!='Original':
                    for tolerance in (0,1,2):
                        # Baseline density is over the SAME eligibility universe.
                        ov=overlap_values(selections[key]['sequence'],labels,valid & eligibility['sequence'],tolerance)
                        overlaps.append(dict(sample_id=parent,condition=condition,repeat=repeat,tolerance=tolerance,annotation_kind=annotation_kind(config),**ov))
    metric_rows=[]
    for condition,repeat in conditions:
        key=(condition,repeat)
        if not all_y[key]: continue
        values=metric_values(config.task_type,np.concatenate(all_y[key]),np.concatenate(all_p[key]),threshold)
        if residue_task:
            values={'pooled_'+k:v for k,v in values.items()}
            sub=pd.DataFrame([r for r in per_protein if r['condition']==condition and r['repeat']==repeat])
            for col in sub.columns.difference(['sample_id','condition','repeat']):
                a=sub[col].to_numpy(float); a=a[np.isfinite(a)]
                values['macro_'+col]=float(a.mean()) if len(a) else float('nan')
                values['n_macro_'+col]=len(a)
        metric_rows.append(dict(condition=condition,repeat=repeat,**values))
    metrics=pd.DataFrame(metric_rows)
    if metrics.empty:
        raise ValueError('No valid evaluation targets in dataset')
    original_metrics=metrics[metrics.condition=='Original'].iloc[0]
    for col in list(metrics.columns):
        if col in {'condition','repeat'} or col.startswith('n_'): continue
        sign=1 if col.endswith(('mae','rmse')) else -1
        metrics['drop_'+col]=sign*(metrics[col]-original_metrics[col])
    metrics.to_csv(dest/'condition_metrics.csv',index=False)
    table_rows = []
    for row in metrics.to_dict('records'):
        item = benchmark_row(config.name, row, seed=seed, stage="masking", masking=True)
        item.update(condition=row['condition'], repeat=row['repeat'])
        original = benchmark_row(config.name, original_metrics.to_dict(), seed=seed, masking=True)
        item['performance_drop'] = (item['value'] - original['value']) * (-1 if item['higher_is_better'] else 1)
        table_rows.append(item)
    save_benchmark_table(table_rows, dest/'benchmark_masking_table.csv')
    ef=pd.DataFrame(effects);ef.to_csv(dest/'sample_effects.csv',index=False)
    pd.DataFrame(per_protein).to_csv(dest/'protein_metrics.csv',index=False)
    pd.DataFrame(overlaps).to_csv(dest/'annotation_overlap.csv',index=False)
    pd.DataFrame(audit).to_csv(dest/'selection_audit.csv',index=False)
    comparisons={}
    for col in ef.columns.difference(['sample_id','condition','repeat']):
        top=ef[ef.condition=='Targeted'].set_index('sample_id')[col]
        for control in ['Random','Bottom']:
            ctr=ef[ef.condition==control].groupby('sample_id')[col].mean()
            comparisons[col+'_Targeted_minus_'+control]=paired_bootstrap(top-ctr,args.random_seed,args.n_bootstrap)
    # Pair per-protein PERFORMANCE degradation too, independent of probability change.
    pm=pd.DataFrame(per_protein)
    for col in pm.columns.difference(['sample_id','condition','repeat']):
        top=pm[pm.condition=='Targeted'].set_index('sample_id')[col]
        for control in ['Random','Bottom']:
            ctr=pm[pm.condition==control].groupby('sample_id')[col].mean()
            comparisons[col+'_drop_Targeted_minus_'+control]=paired_bootstrap(ctr-top,args.random_seed,args.n_bootstrap)
    if overlaps:
        ovf=pd.DataFrame(overlaps)
        for tolerance in (0,1,2):
            ov=ovf[ovf.tolerance==tolerance]
            for metric in ['precision','recall','lift']:
                top=ov[ov.condition=='Targeted'].set_index('sample_id')[metric]
                rand=ov[ov.condition=='Random'].groupby('sample_id')[metric].mean()
                comparisons[f'annotation_{metric}_tolerance{tolerance}_Targeted_minus_Random']=paired_bootstrap(top-rand,args.random_seed,args.n_bootstrap)
    write_json(dest/'paired_comparisons.json',comparisons)
    # Each random trial gets a dataset metric first; never score averaged predictions.
    numeric=[c for c in metrics.columns if c not in ['condition','repeat']]
    metrics.groupby('condition')[numeric].agg(['mean','std','count']).to_csv(dest/'condition_summary.csv')
    sha=hashlib.sha256()
    with checkpoint_path.open('rb') as fp:
        for block in iter(lambda:fp.read(2**20),b''): sha.update(block)
    write_json(dest/'protocol.json',dict(dataset=config.name,model=args.model_label,seed=seed,checkpoint=str(checkpoint_path),checkpoint_sha256=sha.hexdigest(),
        ratio=args.ratio,rounding='ceil; minimum 1 if eligible count > 0',random_repeats=args.random_repeats,random_seed=args.random_seed,
        score_source=args.score_source,selection_scope=args.selection_scope,mask_operator='tokenizer.mask_token_id',
        attention_mask='unchanged',pool_support='original residue mask; includes newly masked positions',
        ranking='original input only; overlap scores averaged; ties randomly ordered reproducibly',
        chunk_rule='select globally per parent; same positions in all chunks; mean overlapping probabilities',
        pair_rule='10% independently in each branch',threshold=threshold,threshold_source='validation checkpoint',
        annotation_kind=annotation_kind(config),max_residues=args.max_residues,chunk_overlap=args.chunk_overlap,
        debug_max_test_samples=args.max_test_samples,protein_count=len(groups),chunk_count=len(dataset),
        ap_definition='sklearn average_precision_score; not trapezoidal PR-AUC',
        macro_roc='exclude single-class proteins',macro_ap='exclude no-positive proteins; include all-positive proteins',
        interpretation='selected set sensitivity, not a causal importance estimate for each individual residue',
        torch_version=torch.__version__,model_hparams=checkpoint['model_hparams']))
    return metrics.assign(dataset=config.name,model=args.model_label,seed=seed)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint-root',type=Path,required=True)
    p.add_argument('--results-dir',type=Path,required=True)
    p.add_argument('--data-root',type=Path,default=Path('/home/genetics/junkim/final_dataset'))
    p.add_argument('--datasets',default='PDB,IEDB,liberis')
    p.add_argument('--seeds',default='42,43,44')
    p.add_argument('--model-label',default='Proposed Model')
    p.add_argument('--ratio',type=float,default=.1)
    p.add_argument('--random-repeats',type=int,default=10)
    p.add_argument('--random-seed',type=int,default=20260915)
    p.add_argument('--n-bootstrap',type=int,default=1000)
    p.add_argument('--batch-size',type=int,default=4)
    p.add_argument('--max-residues',type=int,default=1022)
    p.add_argument('--chunk-overlap',type=int,default=128)
    p.add_argument('--max-test-samples',type=int)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--no-amp',dest='amp',action='store_false')
    p.add_argument('--save-masked-predictions',action='store_true')
    p.add_argument('--score-source',choices=['selector','positive_probability'],default='selector')
    p.add_argument('--selection-scope',choices=['input','labeled'],default='input')
    a=p.parse_args()
    if not 0<a.ratio<1 or a.random_repeats<2 or a.batch_size<1 or a.n_bootstrap<100:
        p.error('Require 0<ratio<1, repeats>=2, batch>=1, bootstrap>=100')
    if not 0<=a.chunk_overlap<a.max_residues: p.error('Require 0<=overlap<max_residues')
    if a.results_dir.exists(): p.error('results-dir already exists; choose a new directory')
    names=parse_datasets(a.datasets);seeds=[int(s) for s in a.seeds.split(',')]
    jobs=[(get_dataset_config(n),s,a.checkpoint_root/n/'cf_rationale'/f'seed_{s}'/'best_model.pt') for n in names for s in seeds]
    missing=[str(path) for _,_,path in jobs if not path.is_file()]
    if missing: p.error('Missing checkpoints:\n'+'\n'.join(missing))
    a.results_dir.mkdir(parents=True)
    write_json(a.results_dir/'annotation_inventory.json',[dict(dataset=c.name,task=c.task_type,annotation_kind=annotation_kind(c),
        declared_target_columns=list(c.target_columns),note='schema inventory; raw label provenance not independently verified') for c in DATASET_CONFIGS.values()])
    tables=[]
    for config,seed,path in jobs:
        a.current_seed=seed
        tables.append(evaluate(config,path,a.results_dir/config.name/f'seed_{seed}',a,torch.device(a.device)))
        torch.cuda.empty_cache()
    combined=pd.concat(tables,ignore_index=True)
    combined.to_csv(a.results_dir/'all_condition_metrics.csv',index=False)
    # Reduce random repetitions BEFORE summarizing training seeds.
    numeric=combined.select_dtypes('number').columns.difference(['seed','repeat'])
    per_seed=combined.groupby(['dataset','model','seed','condition'])[numeric].mean().reset_index()
    per_seed.to_csv(a.results_dir/'per_seed_metrics.csv',index=False)
    per_seed.groupby(['dataset','model','condition'])[numeric].agg(['mean','std','count']).to_csv(a.results_dir/'three_seed_summary.csv')
    print('Saved:',a.results_dir)


if __name__=='__main__': main()
