"""Joint SCOPE training with weak video bags and known CueBench temporal intervals."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .model import SCOPE, base_objective, prediction_loss, hard_normal_rank_loss
from .data import Features, read, validity, endpoints, temporal_batch
from .infer import score_video


def frame_ap(labels, scores):
    labels, scores=np.asarray(labels),np.asarray(scores)
    order=np.argsort(-scores,kind='stable');y=labels[order];s=scores[order]
    if not len(y) or not y.sum() or not np.any(y==0):raise ValueError('Temporal development set needs both classes')
    last=np.r_[np.flatnonzero(np.diff(s)),len(s)-1];tp=np.cumsum(y,dtype=np.float64)[last]
    return float(np.sum(np.diff(np.r_[0.,tp])/tp[-1]*(tp/(last+1))))


def validation_ap(model, rows, features, device):
    model.eval();labels=[];scores=[]
    for row in rows:
        streams=score_video(model,row,features,device)
        ts=np.array([r['decision_time'] for r in streams]);values=np.array([r['score'] for r in streams])
        t=np.arange(row['frame_count'],dtype=np.float64)/row['fps'];t=t[t<row['duration']]
        held=values[np.searchsorted(ts,t,side='right')-1]
        known=np.zeros(len(t),dtype=bool);y=np.zeros(len(t),dtype=np.uint8)
        for lo,hi in row['known_intervals']:known|=(t>=lo)&(t<hi)
        for ev in row['events']:y[(t>=ev['start'])&(t<ev['end'])]=1
        labels.extend(y[known]);scores.extend(held[known])
    return frame_ap(labels,scores)


def joint_loss(model, x, ends, labels, count, tx, tend, ty, cfg, device):
    out=model(x,validity(ends,device))
    mil=base_objective(out,labels,count)
    branch=base_objective({'logits':out['auxiliary_logits']},labels,count)
    forecast=prediction_loss(out)
    rank=hard_normal_rank_loss(out,labels,count,cfg['rank_margin'])
    temporal=model(tx,validity(tend,device))
    supervised=F.binary_cross_entropy_with_logits(temporal['logits'],ty)
    loss=(mil+cfg['branch_mil_coefficient']*branch+cfg['prediction_coefficient']*forecast
          +cfg['rank_coefficient']*rank+cfg['temporal_coefficient']*supervised)
    return loss,dict(mil=float(mil.detach()),branch=float(branch.detach()),prediction=float(forecast.detach()),rank=float(rank.detach()),temporal=float(supervised.detach()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--metadata-dir',type=Path,required=True)
    p.add_argument('--features',type=Path,required=True)
    p.add_argument('--initial-checkpoint',type=Path,required=True)
    p.add_argument('--config',type=Path,default=Path('configs/scope.json'))
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--resume',type=Path)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--epochs',type=int)
    p.add_argument('--max-steps',type=int,help='Limit epoch steps for an implementation smoke check')
    a=p.parse_args();cfg=json.loads(a.config.read_text())
    if a.epochs:cfg['training']['epochs']=a.epochs
    torch.set_num_threads(4);torch.set_float32_matmul_precision('high');torch.manual_seed(cfg['seed']);rng=np.random.default_rng(cfg['seed'])
    train=read(a.metadata_dir/'train.jsonl');development=read(a.metadata_dir/'validation.jsonl');test=read(a.metadata_dir/'test.jsonl')
    train_ids={r['video_id'] for r in train};val_ids={r['video_id'] for r in development};test_ids={r['video_id'] for r in test}
    if train_ids&val_ids or train_ids&test_ids or val_ids&test_ids:raise ValueError('Overlapping data splits')
    core=[r for r in train if r['dataset'] in ('ucf_crime','xd_violence')]
    normal=sorted([r for r in core if r['label']=='normal'],key=lambda r:r['video_id'])
    positive=sorted([r for r in core if r['label']=='anomaly'],key=lambda r:r['video_id'])
    temporal=[r for r in train if r['dataset']=='CueBench' and r['coverage']=='annotated_intervals']
    temporal_val=[r for r in development if r['dataset']=='CueBench' and r['coverage']=='annotated_intervals']
    if not all([normal,positive,temporal,temporal_val]):raise ValueError('Missing core video bags or CueBench temporal splits')
    features=Features(a.features)
    initial=torch.load(a.resume or a.initial_checkpoint,map_location='cpu',weights_only=True)
    model=SCOPE().to(a.device);model.load_state_dict(initial.get('state_dict',initial.get('model',initial)),strict=True)
    pred=list(model.input_norm.parameters())+list(model.predictor.parameters())+list(model.predict_delta.parameters())+[model.position,model.horizon]
    head=list(model.diff_project.parameters())+list(model.context_gate.parameters())+list(model.compare.parameters())
    optimizer=torch.optim.Adam([{'params':model.encoder.parameters(),'lr':cfg['encoder_lr']},{'params':pred,'lr':cfg['predictor_lr']},{'params':head,'lr':cfg['head_lr']}],weight_decay=cfg['weight_decay'])
    best=-1.;start=1
    if a.resume:
        optimizer.load_state_dict(initial['optimizer']);best=initial['best'];start=initial['epoch']+1
        rng.bit_generator.state=initial['numpy_rng'];torch.set_rng_state(initial['torch_rng'])
        if str(a.device).startswith('cuda') and initial.get('cuda_rng') is not None:torch.cuda.set_rng_state(initial['cuda_rng'])
    a.output_dir.mkdir(parents=True,exist_ok=True)
    per=cfg['training']['videos_per_class'];count=cfg['training']['instances_per_video']
    steps=math.ceil(max(len(normal),len(positive))/per)
    if a.max_steps:steps=min(steps,a.max_steps)
    def save(name,epoch):
        checkpoint=dict(state_dict=model.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch,best=best,config=cfg,numpy_rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state() if str(a.device).startswith('cuda') else None)
        tmp=a.output_dir/('.'+name+'.tmp');torch.save(checkpoint,tmp);tmp.replace(a.output_dir/name)
    for epoch in range(start,cfg['training']['epochs']+1):
        model.train();orders=[rng.permutation(len(normal)),rng.permutation(len(positive))];total=0.
        for step in range(steps):
            windows=[];endpoints_all=[]
            for rows,order in zip((normal,positive),orders):
                for i in range(per):
                    row=rows[order[(step*per+i)%len(order)]]
                    n=len(features.get(row)[0]);ends=endpoints(n,count,rng)
                    windows.append(features.windows(row,ends));endpoints_all.append(ends)
            x=torch.from_numpy(np.concatenate(windows)).to(a.device);ends=np.concatenate(endpoints_all)
            labels=torch.tensor([0]*per+[1]*per,device=a.device)
            tx,tend,ty=temporal_batch(temporal,features,rng,a.device,cfg['temporal_instances'])
            loss,parts=joint_loss(model,x,ends,labels,count,tx,tend,ty,cfg,a.device)
            if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
            optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip'],error_if_nonfinite=True)
            optimizer.step();total+=float(loss.detach())
            if step%50==0:print(json.dumps(dict(epoch=epoch,step=step+1,loss=float(loss.detach()),**parts)),flush=True)
        cpu_rng=torch.get_rng_state();cuda_rng=torch.cuda.get_rng_state() if str(a.device).startswith('cuda') else None
        ap=validation_ap(model,temporal_val,features,a.device)
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:torch.cuda.set_rng_state(cuda_rng)
        if ap>best:best=ap;save('best.pt',epoch)
        save('last.pt',epoch)
        report=dict(epoch=epoch,known_frame_development_ap=ap,best=best,mean_training_loss=total/steps,limited_steps=a.max_steps)
        with (a.output_dir/'metrics.jsonl').open('a') as f:f.write(json.dumps(report)+'\n')
        print(json.dumps(report),flush=True)
if __name__=='__main__':main()
