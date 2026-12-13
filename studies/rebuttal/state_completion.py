"""Query successors of representative prefixes to control state-clustering coverage."""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from studies.rebuttal.matched_extraction import (SEEDS,RADII,leader,collect,name_readout,predictions,select,evaluate_frozen,sha)
from tools.scale_pipeline import build_model_for
from zoology.mixers.tally_orbit import OrbitField


@torch.no_grad()
def successors(model,orbit,km,hidden,training,nt,device):
    full=hidden.reshape(-1,hidden.shape[-1])
    with threadpool_limits(limits=4):assignment=km.predict(full)
    distances=np.sum((full-km.cluster_centers_[assignment])**2,axis=1)
    queries=[];sources=[];symbols=[]
    for state in range(km.n_clusters):
        members=np.flatnonzero(assignment==state)
        chosen=members[np.argsort(distances[members],kind='stable')[:5]]
        for member in chosen:
            row,pos=divmod(int(member),training.shape[1]);prefix=training[row,:pos+1]
            for a in range(nt):
                queries.append(np.r_[prefix,a]);sources.append(state);symbols.append(a)
    labels=[]
    for lo in range(0,len(queries),128):
        batch=queries[lo:lo+128];x=np.zeros((128,training.shape[1]+1),dtype=np.int64)
        for i,word in enumerate(batch):x[i,:len(word)]=word
        model(torch.tensor(x,device=device),return_embeddings=True)
        end=orbit.last_state[torch.arange(len(batch),device=device),torch.tensor([len(w)-1 for w in batch],device=device)]
        with threadpool_limits(limits=4):labels.extend(km.predict(end.cpu().numpy()).tolist())
    K=km.n_clusters;keys=(np.array(symbols)*K+np.array(sources))*K+np.array(labels)
    values,counts=np.unique(keys,return_counts=True);delta=np.full((nt,K),-1,dtype=np.int64);votes=np.zeros((nt,K),dtype=int)
    for key,count in zip(values,counts):
        cell,target=divmod(int(key),K);a,s=divmod(cell,K)
        if count>votes[a,s]:votes[a,s]=count;delta[a,s]=target
    return delta,{'query_words':len(queries),'query_tokens':sum(map(len,queries)),'padded_positions':((len(queries)+127)//128)*128*(training.shape[1]+1),
                  'successor_consistency':float(votes.sum()/len(queries)),'missing':int((delta<0).sum())}


def run(seed):
    begin=time.time();group='a7';device='cuda';nt=5
    model,vocab=build_model_for(group,device)
    checkpoint=ROOT/f'checkpoints/orbit-gdp-{group}-lr3e-4-s{seed}.pt'
    model.load_state_dict(torch.load(checkpoint,map_location=device),strict=True)
    orbit=[m for m in model.modules() if isinstance(m,OrbitField)][0]
    words=lambda n,s:np.random.default_rng(s).integers(nt,size=(n,128),dtype=np.int64)
    training=words(1024,SEEDS['structure']);naming=words(2048,SEEDS['naming']);selection=words(256,SEEDS['selection'])
    teacher_naming,_=collect(model,orbit,naming,device)
    teacher_selection,_=collect(model,orbit,selection,device)
    _,hidden=collect(model,orbit,training,device,states=True)
    full=hidden.reshape(-1,hidden.shape[-1]);sample=full[np.linspace(0,len(full)-1,65536,dtype=int)]
    start=orbit.start.detach().float().cpu().numpy();start/=np.linalg.norm(start)
    counts={};radial=[]
    for radius in RADII:
        centers=leader(np.concatenate([start[None],sample]),radius)
        radial.append({'radius':radius,'K':None if centers is None else len(centers)})
        if centers is not None and len(centers) not in counts:counts[len(centers)]=centers
    out=Path(__file__).parent/f'results/completion/a7-{seed}';out.mkdir(parents=True,exist_ok=True)
    rec={'group':group,'seed':seed,'checkpoint_sha256':sha(checkpoint),'source_sha256':sha(Path(__file__)),
         'methods':{'completion':[]},'selection':{},'radii':radial,'amended_coverage_control':True}
    artifacts={}
    for K,centers in counts.items():
        with threadpool_limits(limits=4):
            km=KMeans(n_clusters=K,init=centers,n_init=1,max_iter=100,random_state=SEEDS['structure'],algorithm='lloyd').fit(sample)
            initial=int(km.predict(start[None])[0])
        delta,meta=successors(model,orbit,km,hidden,training,nt,device)
        teacher_out,named=name_readout(delta,initial,naming,teacher_naming)
        agree=float((predictions(delta,teacher_out,initial,selection)==teacher_selection).mean())
        key=f'completion-{K}';artifact={'delta':delta,'start':initial,'teacher_readout':teacher_out}
        artifacts[key]=artifact;file=out/(key+'.npz');np.savez_compressed(file,**artifact)
        rec['methods']['completion'].append({'id':key,'K':K,**meta,'teacher_naming':named,
             'selection_agreement':agree,'structure_file':file.name,'structure_sha256':sha(file)})
        print(group,seed,key,meta,'agreement',agree,flush=True)
    rec['selection']['completion']=select(rec['methods']['completion'])
    frozen=out/'frozen-selection.json';frozen.write_text(json.dumps(rec,indent=2)+'\n')
    from tools.synthetic_teachers import group_automaton
    truth,e=group_automaton(group)
    assert len(truth)==nt
    test={L:np.random.default_rng(SEEDS['test']+L).integers(nt,size=(64,L),dtype=np.int64) for L in (128,2048,32768)}
    rec['frozen_selection_sha256']=sha(frozen)
    evaluate_frozen(rec,artifacts,naming,selection,test,truth,e,out)
    rec['seconds']=time.time()-begin
    (out/'report.json').write_text(json.dumps(rec,indent=2)+'\n')
    print('COMPLETION RESULT',seed,rec['selection'],[(c['id'],c['task_verification']) for c in rec['methods']['completion']],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int);args=p.parse_args();torch.set_num_threads(4)
    for seed in ([args.seed] if args.seed else [12301,12302,12303]):run(seed)
