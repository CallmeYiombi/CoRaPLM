#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train comparable standard-head PLM baselines on the project datasets.

Only this script and test_plm_compare.py are changed; input.py/evaluation.py
remain the project's original shared data/metric implementations.
"""
import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import argparse, json, random, time, traceback
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
from input import DATASET_CONFIGS, get_dataset_config, load_dataset_split, resolve_dataset_name
from evaluation import calculate_metrics, find_optimal_threshold, set_seed
from train_val_v4 import (SequenceTaskDataset, SequenceCollator, move_batch,
    infer_task_dimensions, compute_target_normalization, aggregate_chunk_predictions, IGNORE_INDEX)

MODEL_IDS = {"esm2_150m":"facebook/esm2_t30_150M_UR50D", "esmc_300m":"biohub/ESMC-300M",
             "dplm_150m":"Synthyra/DPLM-150M", "protmamba":""}

class StandardHead(nn.Module):
    """Shared MLP head used for all backbones (token-wise for residue tasks)."""
    def __init__(self, width, output_dim, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(width), nn.Dropout(dropout),
            nn.Linear(width, width), nn.GELU(), nn.Dropout(dropout), nn.Linear(width, output_dim))
    def forward(self, x): return self.net(x)

class PLMTaskModel(nn.Module):
    def __init__(self, model_id, task_type, output_dim, target_mean=None, target_std=None,
                 trust_remote_code=False, freeze_backbone=False, dropout=.1, input_type="sequence"):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_id, trust_remote_code=trust_remote_code)
        cfg = self.backbone.config
        self.hidden_size = int(getattr(cfg, "hidden_size", getattr(cfg, "d_model", 0)))
        if not self.hidden_size: raise ValueError(f"Cannot infer backbone hidden size: {model_id}")
        self.task_type, self.input_type = task_type, input_type
        self.head = StandardHead(self.hidden_size, output_dim, dropout)
        self.pair_head = StandardHead(self.hidden_size * 4, output_dim, dropout) if input_type in {"protein_pair", "antibody_pair"} else None
        self.register_buffer("target_mean", torch.as_tensor(np.asarray(target_mean if target_mean is not None else [0]), dtype=torch.float32).reshape(1,-1))
        self.register_buffer("target_std", torch.as_tensor(np.asarray(target_std if target_std is not None else [1]), dtype=torch.float32).reshape(1,-1))
        if freeze_backbone:
            for p in self.backbone.parameters(): p.requires_grad_(False)
    def encode(self, ids, mask):
        out = self.backbone(input_ids=ids, attention_mask=mask, return_dict=True)
        hidden = getattr(out, "last_hidden_state", None)
        if hidden is None: raise RuntimeError("Backbone output has no last_hidden_state")
        residue_mask = mask.bool().clone()
        if residue_mask.shape[1]: residue_mask[:,0] = False
        lengths = mask.sum(1)
        for i, n in enumerate(lengths.tolist()):
            if n > 1: residue_mask[i, n-1] = False
        pooled = (hidden * residue_mask.unsqueeze(-1)).sum(1) / residue_mask.sum(1, keepdim=True).clamp_min(1)
        return hidden, residue_mask, pooled
    def forward(self, batch):
        if "input_ids_a" in batch:
            _,_,a = self.encode(batch["input_ids_a"],batch["attention_mask_a"])
            _,_,b = self.encode(batch["input_ids_b"],batch["attention_mask_b"])
            if self.pair_head is None: raise ValueError("Pair input requires pair head")
            return self.pair_head(torch.cat((a,b,(a-b).abs(),a*b),dim=-1))
        hidden,_,pooled = self.encode(batch["input_ids"],batch["attention_mask"])
        return self.head(hidden if self.task_type.startswith("residue_") else pooled)

def get_output(model, logits):
    if model.task_type == "binary_classification": return torch.sigmoid(logits.reshape(-1))
    if model.task_type in {"multiclass_classification","residue_binary_classification","residue_multiclass_classification"}: return torch.softmax(logits, dim=-1)
    return logits

def loss_for(task, logits, target, valid_mask=None, class_weights=None):
    if task == "binary_classification": return nn.functional.binary_cross_entropy_with_logits(logits.reshape(-1), target.float().reshape(-1))
    if task == "multiclass_classification": return nn.functional.cross_entropy(logits, target.long(), weight=class_weights)
    if task in {"regression","multioutput_regression"}: return nn.functional.smooth_l1_loss(logits, target.float().reshape_as(logits))
    if task.startswith("residue_"):
        mask = target.ne(IGNORE_INDEX) if valid_mask is None else (valid_mask & target.ne(IGNORE_INDEX))
        if not mask.any(): return logits.sum() * 0
        return nn.functional.cross_entropy(logits[mask], target[mask].long(), weight=class_weights)
    raise ValueError(f"Unsupported task: {task}")

def _residue_metrics(config, frame, pred_by_id, threshold=None):
    ys=[]; probs=[]; masks=[]; pred_rows=[]
    for row in frame.to_dict("records"):
        sid=str(row["sample_id"]); y=np.asarray(row["target"],dtype=np.int64); valid=np.asarray(row.get("valid_mask",np.ones(len(y))),dtype=bool)
        p=pred_by_id.get(sid)
        if p is None: continue
        n=min(len(y),len(p)); y=y[:n]; valid=valid[:n]; p=p[:n]
        ys.append(y); probs.append(p); masks.append(valid)
        for j in range(n):
            pred_rows.append({"sample_id":sid,"residue_index":j,"actual":int(y[j]),"valid":bool(valid[j]),
                "probability":float(p[j,1]) if config.task_type=="residue_binary_classification" else json.dumps(p[j].tolist()),
                "predicted":int(p[j,1]>=threshold) if config.task_type=="residue_binary_classification" else int(np.argmax(p[j]))})
    if not ys: raise ValueError("No residue predictions could be aligned to dataset targets")
    maxlen=max(map(len,ys)); nclass=probs[0].shape[-1]
    yarr=np.full((len(ys),maxlen),IGNORE_INDEX,dtype=np.int64); parr=np.zeros((len(ys),maxlen,nclass),dtype=np.float32); marr=np.zeros((len(ys),maxlen),bool)
    for i,(y,p,m) in enumerate(zip(ys,probs,masks)): yarr[i,:len(y)]=y; parr[i,:len(y)]=p; marr[i,:len(y)]=m
    if config.task_type=="residue_binary_classification":
        metrics=calculate_metrics(config.name,config.task_type,yarr,y_prob=parr[:,:,1],threshold=float(threshold),valid_mask=marr,include_all=True)
    else: metrics=calculate_metrics(config.name,config.task_type,yarr,y_prob=parr,valid_mask=marr,include_all=True)
    return metrics,pd.DataFrame(pred_rows)

@torch.no_grad()
def evaluate(model, loader, config, frame, device, target_names=None, class_weights=None):
    model.eval(); ids=[]; parents=[]; ys=[]; outs=[]; residue_probs={}; total=0.; batches=0
    for raw in loader:
        batch=move_batch(raw,device); logits=model(batch); target=batch["targets"]
        loss=loss_for(config.task_type,logits,target,batch.get("valid_mask"),class_weights)
        total+=float(loss.detach().cpu()); batches+=1
        out=get_output(model,logits).detach().cpu().numpy()
        if config.task_type.startswith("residue_"):
            starts=raw["chunk_starts"]
            for i,(sid,start) in enumerate(zip(raw["parent_sample_ids"],starts)):
                # Collator stores residues at token positions [1..L]; strip BOS/EOS.
                # Use sequence length, not annotated-valid count: secondary
                # structure masks can contain gaps inside a sequence.
                n=len(raw["sequences"][i])
                chunk=out[i,1:1+n]
                dest=residue_probs.setdefault(str(sid),{})
                for j,prob in enumerate(chunk):
                    pos=int(start)+j
                    if pos in dest: dest[pos].append(prob)
                    else: dest[pos]=[prob]
        else:
            ids.extend(raw["sample_ids"]); parents.extend(raw.get("parent_sample_ids",raw["sample_ids"]))
            ys.append(target.detach().cpu().numpy()); outs.append(out)
    avg_loss=total/max(1,batches)
    if config.task_type.startswith("residue_"):
        frame_ids=frame["sample_id"].astype(str).tolist(); aligned={}
        for sid, positions in residue_probs.items():
            aligned[sid]=np.asarray([np.mean(positions[i],axis=0) for i in sorted(positions)],dtype=np.float32)
        # Threshold is selected downstream for residue binary; return predictions now.
        if config.task_type=="residue_binary_classification":
            y=[]; p=[]
            for row in frame.to_dict("records"):
                sid=str(row["sample_id"])
                if sid in aligned:
                    n=min(len(row["target"]),len(aligned[sid])); mask=np.asarray(row.get("valid_mask",[1]*n),bool)[:n]
                    y.extend(np.asarray(row["target"],int)[:n][mask]); p.extend(aligned[sid][:n,1][mask])
            threshold,_=find_optimal_threshold(np.asarray(y),np.asarray(p),"best_f1")
        else: threshold=None
        metrics,pred_df=_residue_metrics(config,frame,aligned,threshold)
        return metrics,avg_loss,threshold,pred_df
    y=np.concatenate(ys); out=np.concatenate(outs); pids,y,out=aggregate_chunk_predictions(parents,y,out)
    if config.task_type=="binary_classification":
        threshold,_=find_optimal_threshold(y,out,"best_f1"); metrics=calculate_metrics(config.name,config.task_type,y,y_prob=out,threshold=threshold,include_all=True)
        pred_df=pd.DataFrame({"sample_id":pids,"actual":y.astype(int),"probability":out,"predicted":(out>=threshold).astype(int)})
    elif config.task_type=="multiclass_classification":
        threshold=None; metrics=calculate_metrics(config.name,config.task_type,y,y_prob=out,include_all=True)
        pred_df=pd.DataFrame({"sample_id":pids,"actual":y.astype(int),"predicted":out.argmax(1)})
        for j in range(out.shape[1]): pred_df[f"prob_class_{j}"]=out[:,j]
    else:
        threshold=None; metrics=calculate_metrics(config.name,config.task_type,y,y_pred=out,target_names=target_names,include_all=True)
        pred_df=pd.DataFrame({"sample_id":pids,"actual":[np.asarray(v).tolist() for v in y],"predicted":[np.asarray(v).tolist() for v in out]})
    return metrics,avg_loss,threshold,pred_df

def parse_names(value):
    if value.strip().lower()=="all": return list(DATASET_CONFIGS)
    return [resolve_dataset_name(x.strip()) for x in value.split(",") if x.strip()]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',choices=list(MODEL_IDS),required=True); p.add_argument('--backbone',default=None)
    p.add_argument('--trust-remote-code',action='store_true'); p.add_argument('--datasets',default='all')
    p.add_argument('--data-root',type=Path,default=(Path(__file__).resolve().parent/'../final_dataset').resolve())
    p.add_argument('--output-dir',type=Path,default=Path('outputs_plm_compare')); p.add_argument('--seeds',default='42')
    p.add_argument('--epochs',type=int,default=50); p.add_argument('--patience',type=int,default=10); p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--num-workers',type=int,default=4); p.add_argument('--max-residues',type=int,default=1022); p.add_argument('--chunk-overlap',type=int,default=128)
    p.add_argument('--lr',type=float,default=2e-5); p.add_argument('--head-lr',type=float,default=2e-4); p.add_argument('--weight-decay',type=float,default=1e-2)
    p.add_argument('--dropout',type=float,default=.1); p.add_argument('--freeze-backbone',action='store_true')
    p.add_argument('--max-train-samples',type=int); p.add_argument('--max-valid-samples',type=int); p.add_argument('--no-amp',action='store_true')
    args=p.parse_args(); args.datasets=parse_names(args.datasets); args.seeds=[int(x) for x in args.seeds.split(',') if x.strip()]
    args.data_root=args.data_root.expanduser().resolve(); args.output_dir=args.output_dir.expanduser().resolve()
    model_id=args.backbone or MODEL_IDS[args.model]
    if not model_id: p.error('For ProtMamba provide a Transformers-compatible single-sequence wrapper with --backbone.')
    if not args.data_root.is_dir(): p.error(f'Dataset directory does not exist: {args.data_root}')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); rows=[]
    print(f'[INFO] model={args.model} backbone={model_id} device={device} datasets={len(args.datasets)} seeds={args.seeds}')
    for dname in args.datasets:
      config=get_dataset_config(dname)
      for seed in args.seeds:
        run_dir=args.output_dir/args.model/config.name/f'seed_{seed}'; run_dir.mkdir(parents=True,exist_ok=True); started=time.time()
        try:
          set_seed(seed)
          train_df,_=load_dataset_split(config.name,'train',args.data_root,parse=True,validate=True)
          valid_df,_=load_dataset_split(config.name,'valid',args.data_root,parse=True,validate=True)
          if args.max_train_samples: train_df=train_df.head(args.max_train_samples).copy()
          if args.max_valid_samples: valid_df=valid_df.head(args.max_valid_samples).copy()
          outdim,target_names=infer_task_dimensions(config,train_df,valid_df); mean,std=compute_target_normalization(config,train_df)
          tokenizer=AutoTokenizer.from_pretrained(model_id,trust_remote_code=args.trust_remote_code)
          trds=SequenceTaskDataset(train_df,config,args.max_residues,args.chunk_overlap); vads=SequenceTaskDataset(valid_df,config,args.max_residues,args.chunk_overlap)
          coll=SequenceCollator(tokenizer,config,args.max_residues)
          tr=DataLoader(trds,batch_size=args.batch_size,shuffle=True,num_workers=args.num_workers,collate_fn=coll,pin_memory=device.type=='cuda')
          va=DataLoader(vads,batch_size=args.batch_size,shuffle=False,num_workers=args.num_workers,collate_fn=coll,pin_memory=device.type=='cuda')
          model=PLMTaskModel(model_id,config.task_type,outdim,mean,std,args.trust_remote_code,args.freeze_backbone,args.dropout,config.input_type).to(device)
          # Reweight classification losses using training split only, useful for rare labels.
          class_weights=None
          if config.task_type=='multiclass_classification':
              counts=np.bincount(train_df.target.astype(int),minlength=outdim).astype(np.float32); class_weights=torch.tensor(len(train_df)/(outdim*np.maximum(counts,1)),device=device).clamp(.25,10)
          if config.task_type.startswith('residue_'):
              labels=[]
              for r in train_df.to_dict('records'):
                  vm=r.get('valid_mask',[1]*len(r['target'])); labels += [int(y) for y,m in zip(r['target'],vm) if m and int(y)>=0]
              counts=np.bincount(labels,minlength=outdim).astype(np.float32); class_weights=torch.tensor(len(labels)/(outdim*np.maximum(counts,1)),device=device).clamp(.25,20)
          bp=[x for x in model.backbone.parameters() if x.requires_grad]; hp=list(model.head.parameters())+(list(model.pair_head.parameters()) if model.pair_head else [])
          optim=AdamW([{'params':bp,'lr':args.lr},{'params':hp,'lr':args.head_lr}],weight_decay=args.weight_decay)
          total=max(1,len(tr)*args.epochs); sched=get_linear_schedule_with_warmup(optim,int(.1*total),total)
          best=float('inf'); stale=0; history=[]; best_path=run_dir/'best_model.pt'; amp=device.type=='cuda' and not args.no_amp
          for epoch in range(1,args.epochs+1):
              model.train(); loss_sum=0.; steps=0
              for raw in tr:
                  batch=move_batch(raw,device); optim.zero_grad(set_to_none=True)
                  with torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=amp):
                      logits=model(batch); loss=loss_for(config.task_type,logits,batch['targets'],batch.get('valid_mask'),class_weights)
                  if not torch.isfinite(loss): continue
                  loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); optim.step(); sched.step(); loss_sum+=float(loss.detach()); steps+=1
              metrics,val_loss,threshold,valpred=evaluate(model,va,config,valid_df,device,target_names,class_weights)
              history.append({'epoch':epoch,'train_loss':loss_sum/max(1,steps),'valid_loss':val_loss,'valid_metrics':metrics})
              print(f'[{args.model}/{config.name}/seed{seed}] epoch={epoch} train={loss_sum/max(1,steps):.5f} valid={val_loss:.5f}')
              if np.isfinite(val_loss) and val_loss<best:
                  best=val_loss; stale=0
                  # Save complete inference weights plus architecture/data metadata.
                  torch.save({'model_state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},'dataset_name':config.name,'model_name':args.model,'backbone_name':model_id,
                    'output_dim':outdim,'target_mean':mean,'target_std':std,'task_type':config.task_type,'threshold':threshold,'seed':seed,'epoch':epoch,
                    'model_hparams':{'dropout':args.dropout,'freeze_backbone':args.freeze_backbone,'input_type':config.input_type,'max_residues':args.max_residues,'chunk_overlap':args.chunk_overlap,'trust_remote_code':args.trust_remote_code},'target_names':target_names},best_path)
                  valpred.to_csv(run_dir/'validation_predictions.csv',index=False)
                  (run_dir/'validation_metrics.json').write_text(json.dumps({'metrics':metrics,'loss':val_loss,'threshold':threshold},indent=2,default=float))
              else:
                  stale+=1
                  if stale>=args.patience: print('[INFO] early stopping'); break
          (run_dir/'history.json').write_text(json.dumps(history,indent=2,default=float))
          rows.append({'model':args.model,'dataset':config.name,'seed':seed,'status':'ok','best_valid_loss':best,'epochs_ran':len(history),'training_seconds':time.time()-started,'checkpoint':str(best_path)})
        except Exception as e:
          err=f'{type(e).__name__}: {e}'; print(f'[ERROR] {config.name} seed={seed}: {err}')
          (run_dir/'training_error.json').write_text(json.dumps({'dataset':config.name,'seed':seed,'error':err,'traceback':traceback.format_exc()},indent=2))
          rows.append({'model':args.model,'dataset':config.name,'seed':seed,'status':'error','error':err,'checkpoint':str(run_dir/'best_model.pt')})
    args.output_dir.mkdir(parents=True,exist_ok=True)
    expected={(get_dataset_config(d).name,s) for d in args.datasets for s in args.seeds}; present={(r['dataset'],r['seed']) for r in rows}
    for name,seed in sorted(expected-present): rows.append({'model':args.model,'dataset':name,'seed':seed,'status':'not_run','error':'No result row was produced'})
    summary=args.output_dir/f'{args.model}_training_summary.csv'; pd.DataFrame(rows).to_csv(summary,index=False)
    print(f'[DONE] {summary} ({len(rows)} dataset/seed rows)')
if __name__=='__main__': main()
