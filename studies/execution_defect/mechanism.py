"""Predict transport error from fixed checkpoint operators and a finite executor."""
import argparse
import hashlib
import json
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

SOURCE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SOURCE))
from zoology.mixers.tally_orbit import householder_pair, prefix_operator_scan
from tools.prove_all_lengths import task_transitions

LENGTHS = [16,32,64,128,256,512,1024,2048,4096,8192,16384,32768]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(task, seed):
    path = SOURCE / f'results/pushback/PB-{task}-orbit-gdp-nh4-lr1e-3-s{seed}.pt'
    cp = SOURCE / f'results/permframe/AXIS-{task}-orbit-gdp-nh4-s{seed}.json'
    ck = torch.load(path, map_location='cpu')
    sd = ck['state_dict']
    cert = json.loads(cp.read_text())
    p = 'backbone.layers.0.'
    f = p+'sequence_mixer.'
    n = cert['tokens']
    h = sd['backbone.embeddings.word_embeddings.weight'][:n]
    h = F.layer_norm(h, (h.shape[-1],), sd[p+'norm1.weight'], sd[p+'norm1.bias'],
                     ck['config']['model']['layer_norm_epsilon'])
    h = F.layer_norm(h, (h.shape[-1],), sd[f+'input_norm.weight'], sd[f+'input_norm.bias'])
    u,v = F.linear(h, sd[f+'operator_head.weight'], sd[f+'operator_head.bias']).chunk(2,-1)
    Q = householder_pair(u,v).double()
    start = sd[f+'start'].float()
    start = (start / start.norm().clamp_min(1e-6)).double()
    V = torch.tensor(cert['subspace'],dtype=torch.float64)
    P = torch.tensor(cert['frame'],dtype=torch.float64)
    perm = torch.tensor(cert['token_permutations'])
    signs = torch.tensor(cert['token_signs'],dtype=torch.float64)
    c0 = torch.linalg.pinv(P) @ (V.T @ start)
    coords = [c0]; lookup = {tuple(c0.tolist()):0}; rows = []; pending = deque([0])
    while pending:
        g = pending.popleft(); row=[]
        for a in range(n):
            c = torch.zeros_like(c0).scatter_add_(0,perm[a],coords[g]*signs[a])
            key=tuple(c.tolist())
            if key not in lookup:
                lookup[key]=len(coords); coords.append(c); pending.append(len(coords)-1)
            row.append(lookup[key])
        rows.append(row)
    T = torch.tensor(rows).T.contiguous()
    C = torch.stack(coords) @ P.T @ V.T
    truth, e = task_transitions(task)
    labels={0:e}; queue=deque([0]); conflicts=0
    while queue:
        g=queue.popleft()
        for a in range(n):
            h=int(T[a,g]); y=int(truth[a,labels[g]])
            if h in labels: conflicts += labels[h]!=y
            else: labels[h]=y; queue.append(h)
    assert conflicts==0 and len(set(labels.values()))==truth.shape[1]==len(C)
    separation = torch.cdist(C,C)+torch.eye(len(C))*1e6
    return Q,start,T,C,{'checkpoint_sha256':sha(path),'certificate_sha256':sha(cp),
       'states':len(C),'margin':float(separation.min()/2),'bisimulation_conflicts':conflicts,
       'orthogonality_error':float((Q.transpose(-1,-2)@Q-torch.eye(Q.shape[-1])).norm(dim=(-1,-2)).max())}


def moments(Q,start,T,C):
    A,d=Q.shape[:2]; K=len(C); dev=Q.device
    B=torch.zeros(K,d,K,d,dtype=Q.dtype,device=dev)
    U=torch.zeros(K,K,dtype=Q.dtype,device=dev)
    ix=torch.arange(K,device=dev)
    for a in range(A):
        B[T[a],:,ix,:] += Q[a]/A
        U[T[a],ix] += 1/A
    B=B.reshape(K*d,K*d)
    N=sum(torch.kron(q.contiguous(),q.contiguous()) for q in Q)/A
    m=torch.zeros(K,d,dtype=Q.dtype,device=dev); m[0]=start; m=m.flatten()
    pi=torch.zeros(K,dtype=Q.dtype,device=dev); pi[0]=1
    S=torch.outer(start,start).flatten()
    powers=[]
    for j in range(16):
        powers.append((B,U,N))
        if j<15: B=B@B; U=U@U; N=N@N
    out=[]
    for L in LENGTHS:
        mm,pp,ss=m,pi,S
        for j,(b,u,n) in enumerate(powers):
            if (L>>j)&1: mm=b@mm; pp=u@pp; ss=n@ss
        out.append(float(torch.trace(ss.reshape(d,d))-2*(C*mm.reshape(K,d)).sum()+(pp*C.square().sum(-1)).sum()))
    return out


def simulate(Q,start,T,C,nseq=256):
    dev=Q.device; A,d=Q.shape[:2]
    rng=torch.Generator().manual_seed(20260922)
    ids=torch.randint(A,(nseq,max(LENGTHS)),generator=rng).to(dev)
    state=start.expand(nseq,-1).clone(); g=torch.zeros(nseq,dtype=torch.long,device=dev)
    values={}; offset=0
    for L in LENGTHS:
        while offset<L:
            end=min(offset+128,L)
            state=(prefix_operator_scan(Q[ids[:,offset:end]])[:,-1]@state.unsqueeze(-1)).squeeze(-1)
            for t in range(offset,end): g=T[ids[:,t],g]
            offset=end
        errors=(state-C[g]).square().sum(-1)
        pred=torch.cdist(state,C).argmin(-1)
        values[str(L)]={'mse':float(errors.mean()),'mse_se':float(errors.std()/nseq**.5),
          'accuracy':float((pred==g).double().mean()),
          'error_quantiles':torch.quantile(errors,torch.tensor([.1,.5,.9],device=dev,dtype=Q.dtype)).tolist(),
          'exact_accuracy':float((torch.cdist(C[g],C).argmin(-1)==g).double().mean())}
    return values


def run(task,seed,out):
    t=time.time(); Q,start,T,C,meta=load(task,seed)
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    Q,start,T,C=[x.to(dev) for x in (Q,start,T,C)]
    predicted=moments(Q,start,T,C)
    measured=simulate(Q,start,T,C)
    x=np.array(LENGTHS[:4]); y=np.array(predicted[:4])
    slope,intercept=np.polyfit(x,y,1)
    for L,p in zip(LENGTHS,predicted):
        measured[str(L)].update(predicted_mse=p,diffusion_prediction=float(intercept+slope*L),
                               markov_error_bound=min(1,max(0,p)/meta['margin']**2))
    result={'task':task,'seed':seed,**meta,'source_sha256':sha(Path(__file__)),
        'precision':'float32 operators, float64 propagation','nseq':256,'lengths':measured,'seconds':time.time()-t}
    out.mkdir(parents=True,exist_ok=True)
    (out/f'{task}-{seed}.json').write_text(json.dumps(result,indent=2)+'\n')
    print(task,seed,'seconds',round(time.time()-t,1),flush=True)
    print([(L,round(measured[str(L)]['mse'],5),round(measured[str(L)]['predicted_mse'],5),measured[str(L)]['accuracy']) for L in LENGTHS],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--cohort',choices=['calibration','heldout'],required=True)
    p.add_argument('--out',type=Path,required=True); a=p.parse_args()
    torch.set_num_threads(4)
    cohort=[('a5',12311),('a5',12312)] if a.cohort=='calibration' else [('a5',s) for s in range(12313,12316)]+[('s5',s) for s in range(12311,12316)]
    if a.cohort=='heldout' and not (a.out/'frozen-threshold.json').exists():
        raise SystemExit('Freeze the calibration threshold before held-out evaluation.')
    for task,seed in cohort: run(task,seed,a.out)
