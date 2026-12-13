"""Evaluate a fixed second-order margin prediction on withheld checkpoints."""
import argparse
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
from studies.followup import relation_prediction as P
from studies.rebuttal import mechanism as M
HERE=Path(__file__).parent


def predict_curvature(F,s,C,cap):
    E=F-np.eye(len(s));v=E@s;a=(E@v[...,None]).squeeze(-1)
    third=np.linalg.norm(E@a[...,None],axis=(1,2));rho=np.linalg.norm(F,ord=2,axis=(1,2))
    D=C[1:]-s;distance=np.sum(D*D,axis=1);norms=np.sqrt(distance)
    first=2*v@D.T;second=a@D.T
    crossing=np.zeros(len(F),dtype=int);safe=np.zeros_like(crossing);wrong=np.zeros_like(crossing)
    still_safe=np.ones(len(F),dtype=bool)
    weight=np.zeros(len(F));lower_weight=np.zeros(len(F));geometric=np.ones(len(F))
    for n in range(1,cap+1):
        margin=distance[None,:]-n*first-n*(n-1)*second
        hits=(margin<0).any(axis=1)&(crossing==0);crossing[hits]=n
        radius=2*(weight*third)[:,None]*norms[None,:]
        still_safe&=(margin-radius>0).all(axis=1);safe[still_safe]=n
        bad=(margin+radius<0).any(axis=1)&(wrong==0);wrong[bad]=n
        weight+=lower_weight;lower_weight+=geometric;geometric=1+rho*geometric
    return [{'quadratic_prediction':int(p) if p else None,'quadratic_guaranteed_correct_endpoints':int(lo),
             'quadratic_guaranteed_wrong_by':int(hi) if hi else None,'third_difference_norm':float(t)}
            for p,lo,hi,t in zip(crossing,safe,wrong,third)]


def run(task,seed,out,development=False,cap=4096):
    begun=time.time();Q,s,T,C,meta=M.prior.load(task,seed)
    cert=json.loads((ROOT/f'results/permframe/AXIS-{task}-orbit-gdp-nh4-s{seed}.json').read_text())
    _,_,C,construction=M.exact_realization(Q,s,T,cert)
    Q,s,T,C=[x.numpy() for x in (Q,s,T,C)];selected,selection=P.words(T)
    matrices=[]
    for word in selected:
        f=np.eye(len(s))
        for a in word:f=Q[a]@f
        matrices.append(f)
    F=np.stack(matrices)
    with threadpool_limits(limits=1):
        linear,v,a,rho=P.predict(F,s,C,cap);quadratic=predict_curvature(F,s,C,cap)
    pred=[dict(**l,**q,word=list(w)) for l,q,w in zip(linear,quadratic,selected)]
    out.mkdir(parents=True,exist_ok=True)
    artifact=out/f'curvature-{task}-{seed}-operators.npz';np.savez_compressed(artifact,F=F,start=s,prototypes=C)
    record={'task':task,'seed':seed,'partition':'development' if development else 'heldout','checkpoint':meta,
            'selection':selection,'construction':construction,'source_sha256':P.sha(Path(__file__)),
            'protocol_sha256':P.sha(HERE/'PROTOCOL.md'),'amendment_sha256':P.sha(HERE/'AMENDMENTS.md'),
            'cap_repetitions':cap,'predictions':pred,'operators_file':artifact.name,'operators_sha256':P.sha(artifact)}
    destination=out/f'curvature-{task}-{seed}-predictions.json';destination.write_text(json.dumps(record,indent=2)+'\n')
    with threadpool_limits(limits=1):first,excess,max_error=P.observe(F,s,C,v,a,rho,cap)
    observations=[]
    for rec,n,err in zip(pred,first,max_error):
        assert not n or n>rec['quadratic_guaranteed_correct_endpoints']
        assert rec['quadratic_guaranteed_wrong_by'] is None or (n and n<=rec['quadratic_guaranteed_wrong_by'])
        observations.append(dict(**rec,first_wrong_endpoint=int(n) if n else None,
                                 tokens_to_endpoint=int(n*len(rec['word'])) if n else None,
                                 max_endpoint_state_error=float(err),exact_discrete_endpoint=0))
    metrics={}
    for key in ('directional_prediction','magnitude_proxy','quadratic_prediction'):
        rows=[r for r in observations if r['first_wrong_endpoint'] is not None]
        finite=[r for r in rows if r[key] is not None and r[key]>0]
        x=np.array([r[key] for r in finite]);y=np.array([r['first_wrong_endpoint'] for r in finite]);ratio=x/y
        metrics[key]={'observed_failures':len(rows),'finite_predictions':len(finite),
                      'within_factor_two':int(((ratio>=.5)&(ratio<=2)).sum()),
                      'median_absolute_log2_error':float(np.median(np.abs(np.log2(ratio)))),
                      'spearman':float(spearmanr(x,y).statistic)}
    result={k:v for k,v in record.items() if k!='predictions'}
    result.update(prediction_file=destination.name,prediction_sha256=P.sha(destination),observations=observations,
                  censored=int((first==0).sum()),metrics=metrics,seconds=time.time()-begun)
    (out/f'curvature-{task}-{seed}.json').write_text(json.dumps(result,indent=2)+'\n')
    print(task,seed,record['partition'],'relations',len(selected),'censored',result['censored'],'metrics',metrics,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--development',action='store_true')
    p.add_argument('--out',type=Path,default=HERE/'results/curvature');a=p.parse_args();torch.set_num_threads(2)
    for task in ('a5','s5'):
        for seed in ((12311,12312,12313) if a.development else (12314,12315)):
            run(task,seed,a.out,a.development)
