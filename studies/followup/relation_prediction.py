"""Predict repeated-loop endpoint errors from local defect and readout geometry."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from studies.rebuttal import mechanism as M
HERE=Path(__file__).parent


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def encode(obj):return json.dumps(obj,sort_keys=True,separators=(',',':'))


def words(T,max_length=8,cap=128):
    alphabet=[a for a in range(len(T)) if not np.array_equal(T[a],np.arange(T.shape[1]))]
    pending=[((),0)];found=[]
    while pending:
        word,g=pending.pop()
        for a in alphabet:
            w=word+(a,);h=int(T[a,g])
            if h==0:found.append(w)
            elif len(w)<max_length:pending.append((w,h))
    primary=[w for w in found if w!=(1,1,1)]
    if len(primary)>cap:
        primary=sorted(primary,key=lambda w:hashlib.sha256(encode(w).encode()).hexdigest())[:cap]
    primary.sort(key=lambda w:(len(w),w))
    for w in primary:
        g=np.arange(T.shape[1])
        for a in w:g=T[a,g]
        assert np.array_equal(g,np.arange(len(g)))
    return primary,{'enumerated_first_return_words':len(found),'selected_primary':len(primary),
                    'excluded_previously_observed_relation':[1,1,1]}


def predict(F,s,C,cap):
    B,d,_=F.shape;E=F-np.eye(d)
    v=E@s;accel=np.linalg.norm(E@v[...,None],axis=(1,2))
    directions=C[1:]-s;distance=np.sum(directions**2,axis=1);norms=np.sqrt(distance)
    rates=2*v@directions.T
    thresholds=np.divide(distance[None,:],rates,out=np.full_like(rates,np.inf),where=rates>0)
    tangent=np.min(thresholds,axis=1)
    magnitude=np.divide(norms.min()/2,np.linalg.norm(v,axis=1),out=np.full(B,np.inf),where=np.linalg.norm(v,axis=1)>0)
    rho=np.linalg.norm(F,ord=2,axis=(1,2))
    safe=np.zeros(B,dtype=int);unsafe=np.zeros(B,dtype=int);still_safe=np.ones(B,dtype=bool)
    weight=np.zeros(B);geometric=np.ones(B)
    for n in range(1,cap+1):
        bound=weight*accel
        linear=distance[None,:]-n*rates
        radius=2*bound[:,None]*norms[None,:]
        still_safe &= (linear-radius>0).all(axis=1)
        safe[still_safe]=n
        fail=(linear+radius<0).any(axis=1)&(unsafe==0)
        unsafe[fail]=n
        weight+=geometric;geometric=1+rho*geometric
    records=[]
    for i in range(B):
        records.append({'directional_prediction':None if not np.isfinite(tangent[i]) else float(tangent[i]),
                        'magnitude_proxy':None if not np.isfinite(magnitude[i]) else float(magnitude[i]),
                        'one_loop_defect':float(np.linalg.norm(v[i])),
                        'second_difference_norm':float(accel[i]),'loop_operator_norm':float(rho[i]),
                        'guaranteed_correct_endpoints':int(safe[i]),
                        'guaranteed_wrong_by':int(unsafe[i]) if unsafe[i] else None})
    return records,v,accel,rho


def observe(F,s,C,v,accel,rho,cap):
    state=np.tile(s,(len(F),1));first=np.zeros(len(F),dtype=int)
    remainder_excess=0.;max_error=np.zeros(len(F));weight=np.zeros(len(F));geometric=np.ones(len(F))
    directions=C[1:]-s;distance=np.sum(directions**2,axis=1)
    for n in range(1,cap+1):
        state=np.einsum('bij,bj->bi',F,state)
        margins=distance[None,:]-2*(state-s)@directions.T
        failed=(margins<0).any(axis=1)&(first==0);first[failed]=n
        remainder=np.linalg.norm(state-s-n*v,axis=1)
        remainder_excess=max(remainder_excess,float(np.max(remainder-weight*accel)))
        max_error=np.maximum(max_error,np.linalg.norm(state-s,axis=1))
        weight+=geometric;geometric=1+rho*geometric
    assert remainder_excess<1e-9,remainder_excess
    return first,remainder_excess,max_error


def run(task,seed,out,cap=4096):
    begun=time.time();Q,s,T,C,meta=M.prior.load(task,seed)
    cert=json.loads((ROOT/f'results/permframe/AXIS-{task}-orbit-gdp-nh4-s{seed}.json').read_text())
    _,_,C,construction=M.exact_realization(Q,s,T,cert)
    Q,s,T,C=[x.numpy() for x in (Q,s,T,C)]
    selected,selection=words(T)
    matrices=[]
    for w in selected:
        f=np.eye(len(s))
        for a in w:f=Q[a]@f
        matrices.append(f)
    F=np.stack(matrices)
    with threadpool_limits(limits=1):pred,v,accel,rho=predict(F,s,C,cap)
    for w,rec in zip(selected,pred):rec['word']=list(w)
    out.mkdir(parents=True,exist_ok=True)
    artifact=out/f'relations-{task}-{seed}-operators.npz'
    np.savez_compressed(artifact,F=F,start=s,prototypes=C)
    record={'task':task,'seed':seed,'checkpoint':meta,'selection':selection,'construction':construction,
            'source_sha256':sha(Path(__file__)),'protocol_sha256':sha(HERE/'PROTOCOL.md'),
            'cap_repetitions':cap,'predictions':pred,'operators_file':artifact.name,'operators_sha256':sha(artifact)}
    prediction=out/f'relations-{task}-{seed}-predictions.json'
    prediction.write_text(json.dumps(record,indent=2)+'\n')
    with threadpool_limits(limits=1):first,excess,max_error=observe(F,s,C,v,accel,rho,cap)
    values=[]
    for w,rec,n,err in zip(selected,pred,first,max_error):
        assert not n or n>rec['guaranteed_correct_endpoints']
        assert rec['guaranteed_wrong_by'] is None or (n and n<=rec['guaranteed_wrong_by'])
        values.append({**rec,'first_wrong_endpoint':int(n) if n else None,'tokens_to_endpoint':int(n*len(w)) if n else None,
                       'max_endpoint_state_error':float(err),'exact_discrete_endpoint':0})
    uncensored=[r for r in values if r['first_wrong_endpoint'] and r['directional_prediction'] is not None]
    metrics={}
    for key in ['directional_prediction','magnitude_proxy']:
        rows=[r for r in uncensored if r[key] is not None and r[key]>0]
        predicted=np.array([r[key] for r in rows]);observed=np.array([r['first_wrong_endpoint'] for r in rows])
        ratio=predicted/observed
        metrics[key]={'count':len(rows),'within_factor_two':int(((ratio>=.5)&(ratio<=2)).sum()),
                      'median_absolute_log2_error':float(np.median(np.abs(np.log2(ratio)))),
                      'spearman':float(spearmanr(predicted,observed).statistic)}
    result={k:v for k,v in record.items() if k!='predictions'}
    result.update(prediction_file=prediction.name,prediction_sha256=sha(prediction),observations=values,
                  uncensored=len(uncensored),censored=int((first==0).sum()),metrics=metrics,
                  largest_remainder_bound_excess=excess,seconds=time.time()-begun)
    (out/f'relations-{task}-{seed}.json').write_text(json.dumps(result,indent=2)+'\n')
    print(task,seed,'relations',len(values),'censored',result['censored'],'metrics',metrics,'seconds',round(result['seconds'],2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--task');parser.add_argument('--seed',type=int)
    parser.add_argument('--out',type=Path,default=HERE/'results/relations');a=parser.parse_args()
    torch.set_num_threads(2)
    for task,seed in ([(a.task,a.seed)] if a.task else [(t,s) for t in ('a5','s5') for s in (12311,12312,12313)]):
        run(task,seed,a.out)
