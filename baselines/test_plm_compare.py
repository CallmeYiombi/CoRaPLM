#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Independent test evaluation for PLM comparison checkpoints.

Always writes one row for every requested dataset/seed, even if its checkpoint
is absent or evaluation fails. Does not modify input.py or evaluation.py.
"""
import os
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
import argparse, json, traceback
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from input import DATASET_CONFIGS, get_dataset_config, load_dataset_split, resolve_dataset_name
from evaluation import calculate_metrics
from train_val_v4 import SequenceTaskDataset, SequenceCollator, move_batch, aggregate_chunk_predictions
from train_val_plm_compare import PLMTaskModel, get_output, _residue_metrics

def parse_names(value):
    if value.strip().lower()=='all': return list(DATASET_CONFIGS)
    return [resolve_dataset_name(x.strip()) for x in value.split(',') if x.strip()]

def scalar_metrics(metrics):
    return {k:v for k,v in metrics.items() if isinstance(v,(int,float,np.integer,np.floating))}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',choices=['esm2_150m','esmc_300m','dplm_150m','protmamba'],required=True)
    p.add_argument('--datasets',default='all'); p.add_argument('--data-root',type=Path,default=(Path(__file__).resolve().parent/'../final_dataset').resolve())
    p.add_argument('--output-dir',type=Path,default=Path('outputs_plm_compare')); p.add_argument('--seeds',default='42')
    p.add_argument('--batch-size',type=int,default=8); p.add_argument('--num-workers',type=int,default=4)
    p.add_argument('--max-residues',type=int,default=1022); p.add_argument('--chunk-overlap',type=int,default=128)
    p.add_argument('--max-test-samples',type=int,default=None); p.add_argument('--trust-remote-code',action='store_true')
    args=p.parse_args(); args.datasets=parse_names(args.datasets); args.seeds=[int(x) for x in args.seeds.split(',') if x.strip()]
    args.data_root=args.data_root.expanduser().resolve(); args.output_dir=args.output_dir.expanduser().resolve()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); rows=[]
    for dname in args.datasets:
      config=get_dataset_config(dname)
      for seed in args.seeds:
        run_dir=args.output_dir/args.model/config.name/f'seed_{seed}'; ckpt_path=run_dir/'best_model.pt'
        row={'model':args.model,'dataset':config.name,'seed':seed,'status':'error','checkpoint':str(ckpt_path)}
        try:
          if not ckpt_path.is_file():
              row.update(status='missing_checkpoint',error='best_model.pt not found')
              print(f'[MISSING] {ckpt_path}'); rows.append(row); continue
          ckpt=torch.load(ckpt_path,map_location='cpu',weights_only=False)
          frame,_=load_dataset_split(config.name,'test',args.data_root,parse=True,validate=True)
          if args.max_test_samples: frame=frame.sample(n=min(args.max_test_samples,len(frame)),random_state=42).reset_index(drop=True)
          h=ckpt.get('model_hparams',{}); backbone=ckpt['backbone_name']; trust=bool(h.get('trust_remote_code',args.trust_remote_code))
          tokenizer=AutoTokenizer.from_pretrained(backbone,trust_remote_code=trust)
          ds=SequenceTaskDataset(frame,config,int(h.get('max_residues',args.max_residues)),int(h.get('chunk_overlap',args.chunk_overlap)))
          coll=SequenceCollator(tokenizer,config,int(h.get('max_residues',args.max_residues)))
          loader=DataLoader(ds,batch_size=args.batch_size,shuffle=False,num_workers=args.num_workers,collate_fn=coll,pin_memory=device.type=='cuda')
          model=PLMTaskModel(backbone,config.task_type,int(ckpt['output_dim']),ckpt.get('target_mean'),ckpt.get('target_std'),trust,
              bool(h.get('freeze_backbone',False)),float(h.get('dropout',.1)),config.input_type)
          model.load_state_dict(ckpt['model_state_dict'],strict=True); model.to(device).eval()
          threshold=ckpt.get('threshold')
          if config.task_type.startswith('residue_'):
              accum={}
              with torch.no_grad():
                  for raw in loader:
                      batch=move_batch(raw,device); probs=get_output(model,model(batch)).detach().cpu().numpy()
                      for i,(sid,start) in enumerate(zip(raw['parent_sample_ids'],raw['chunk_starts'])):
                          n=len(raw['sequences'][i]); dest=accum.setdefault(str(sid),{})
                          for j,v in enumerate(probs[i,1:1+n]):
                              pos=int(start)+j; dest.setdefault(pos,[]).append(v)
              aligned={sid:np.asarray([np.mean(vals,axis=0) for _,vals in sorted(pos.items())],dtype=np.float32) for sid,pos in accum.items()}
              if config.task_type=='residue_binary_classification' and threshold is None:
                  raise ValueError('Checkpoint has no validation-selected residue threshold')
              metrics,pred_df=_residue_metrics(config,frame,aligned,threshold)
          else:
              ids=[]; parents=[]; ys=[]; outs=[]
              with torch.no_grad():
                  for raw in loader:
                      batch=move_batch(raw,device); pred=model(batch); out=get_output(model,pred).detach().cpu().numpy()
                      ids.extend(raw['sample_ids']); parents.extend(raw.get('parent_sample_ids',raw['sample_ids']))
                      ys.append(batch['targets'].detach().cpu().numpy()); outs.append(out)
              y=np.concatenate(ys); out=np.concatenate(outs); ids,y,out=aggregate_chunk_predictions(parents,y,out)
              if config.task_type=='binary_classification':
                  if threshold is None: raise ValueError('Checkpoint has no validation-selected binary threshold')
                  metrics=calculate_metrics(config.name,config.task_type,y,y_prob=out,threshold=float(threshold),include_all=True)
                  pred_df=pd.DataFrame({'sample_id':ids,'actual':y.astype(int),'probability':out,'predicted':(out>=float(threshold)).astype(int),'threshold':float(threshold)})
              elif config.task_type=='multiclass_classification':
                  metrics=calculate_metrics(config.name,config.task_type,y,y_prob=out,include_all=True)
                  pred_df=pd.DataFrame({'sample_id':ids,'actual':y.astype(int),'predicted':out.argmax(1)})
                  for j in range(out.shape[1]): pred_df[f'prob_class_{j}']=out[:,j]
              else:
                  metrics=calculate_metrics(config.name,config.task_type,y,y_pred=out,target_names=ckpt.get('target_names'),include_all=True)
                  pred_df=pd.DataFrame({'sample_id':ids,'actual':[np.asarray(v).tolist() for v in y],'predicted':[np.asarray(v).tolist() for v in out]})
          run_dir.mkdir(parents=True,exist_ok=True); pred_df.to_csv(run_dir/'test_predictions.csv',index=False)
          details={'model':args.model,'dataset':config.name,'seed':seed,'checkpoint_epoch':ckpt.get('epoch'),'threshold_from_validation':threshold,'metrics':metrics}
          (run_dir/'test_metrics.json').write_text(json.dumps(details,indent=2,default=float))
          # Some metric dictionaries also contain a `threshold` metric. Add
          # metrics first, then assign these canonical run fields so duplicate
          # keys cannot raise TypeError or overwrite the saved validation cut-off.
          row.update(scalar_metrics(metrics))
          row.update(status='ok',checkpoint_epoch=ckpt.get('epoch'),threshold=threshold)
          print(f'[TEST] {args.model}/{config.name}/seed{seed}: {scalar_metrics(metrics)}')
        except Exception as exc:
          err=f'{type(exc).__name__}: {exc}'; row.update(status='error',error=err)
          run_dir.mkdir(parents=True,exist_ok=True)
          (run_dir/'test_error.json').write_text(json.dumps({'dataset':config.name,'seed':seed,'error':err,'traceback':traceback.format_exc()},indent=2))
          print(f'[ERROR] {config.name} seed={seed}: {err}')
        rows.append(row)
    expected={(get_dataset_config(d).name,s) for d in args.datasets for s in args.seeds}; actual={(r['dataset'],r['seed']) for r in rows}
    for name,seed in sorted(expected-actual): rows.append({'model':args.model,'dataset':name,'seed':seed,'status':'not_run','error':'No result row was produced'})
    outdir=args.output_dir/'test_summaries'; outdir.mkdir(parents=True,exist_ok=True)
    summary=outdir/f'{args.model}_test_summary.csv'; pd.DataFrame(rows).to_csv(summary,index=False)
    print(f'[DONE] {summary} ({len(rows)} dataset/seed rows)')
if __name__=='__main__': main()
