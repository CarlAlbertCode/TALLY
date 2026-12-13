"""Matched readouts and exact verification for operator, state and output extraction."""
import argparse
from collections import deque
import hashlib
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
from tools.compile_control import consistency, token_operators
from tools.scale_pipeline import recover_fast

SEEDS={"structure":2026110601,"naming":2026110602,"selection":2026110603,"test":2026110604}
RADII=(.025,.05,.1,.2,.4,.8)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def scan(delta,words,start):
    delta=np.asarray(delta,dtype=np.int64);K=delta.shape[1]
    safe=np.where(delta<0,K,delta)
    safe=np.concatenate([safe,np.full((len(delta),1),K,dtype=np.int64)],axis=1)
    state=np.full(len(words),start,dtype=np.int64);out=np.empty_like(words)
    for t in range(words.shape[1]):
        state=safe[words[:,t],state];out[:,t]=state
    return out


def predictions(delta,readout,start,words):
    return np.r_[readout,-1][scan(delta,words,start)]


def name_readout(delta,start,words,labels):
    states=scan(delta,words,start).ravel();labels=np.asarray(labels).ravel()
    K=delta.shape[1];valid=(states<K)&(labels>=0)
    width=int(labels[valid].max())+1 if valid.any() else 1
    keys,counts=np.unique(states[valid]*width+labels[valid],return_counts=True)
    out=np.full(K,-1,dtype=np.int64);votes=np.zeros(K,dtype=np.int64);totals=np.zeros(K,dtype=np.int64)
    for key,count in zip(keys,counts):
        state,label=divmod(int(key),width);totals[state]+=count
        if count>votes[state]:out[state]=label;votes[state]=count
    return out,{"named_states":int((out>=0).sum()),"states":K,
                "training_label_agreement":float(votes.sum()/max(1,valid.sum())),
                "naming_positions":int(valid.sum())}


def verify(delta,readout,start,truth,truth_start,cap=2000000):
    if delta.ndim!=2 or len(readout)!=delta.shape[1] or len(truth)!=len(delta):
        return {"passed":False,"reason":"shape mismatch"}
    if np.any(delta>=delta.shape[1]) or start<0 or start>=delta.shape[1]:
        return {"passed":False,"reason":"invalid state index"}
    initial=(int(start),int(truth_start));seen={initial};queue=deque([(initial,())]);edges=0
    while queue:
        (s,g),word=queue.popleft()
        if int(readout[s])!=g:
            return {"passed":False,"reason":"output counterexample","word":list(word),
                    "predicted":int(readout[s]),"expected":g,"reachable_pairs_checked":len(seen)}
        for a in range(len(delta)):
            h=int(delta[a,s]);edges+=1
            if h<0:return {"passed":False,"reason":"missing transition","word":list(word+(a,))}
            pair=(h,int(truth[a,g]))
            if pair not in seen:
                seen.add(pair);queue.append((pair,word+(a,)))
                if len(seen)>cap:return {"passed":False,"reason":"verification cap","cap":cap}
    return {"passed":True,"reachable_pairs":len(seen),"transitions_checked":edges,
            "reachable_extracted_states":len({s for s,g in seen}),"reachable_task_states":len({g for s,g in seen})}


def leader(points,radius,cap=4096):
    centers=np.empty((cap,points.shape[1]),dtype=points.dtype);centers[0]=points[0];n=1
    r2=radius*radius
    for x in points[1:]:
        if np.min(np.sum((centers[:n]-x)**2,axis=1))>=r2:
            if n==cap:return None
            centers[n]=x;n+=1
    return centers[:n].copy()


def transition_votes(assignments,words,start,K):
    previous=np.concatenate([np.full((len(words),1),start),assignments[:,:-1]],axis=1)
    keys=(words.ravel()*K+previous.ravel())*K+assignments.ravel()
    keys,counts=np.unique(keys,return_counts=True)
    delta=np.full((int(words.max())+1,K),-1,dtype=np.int64)
    votes=np.zeros_like(delta);total=0;winner=0
    for key,count in zip(keys,counts):
        cell,target=divmod(int(key),K);a,source=divmod(cell,K)
        total+=count
        if count>votes[a,source]:
            winner+=count-votes[a,source];votes[a,source]=count;delta[a,source]=target
    return delta,{"transition_consistency":float(winner/max(total,1)),"missing":int((delta<0).sum())}


def select(candidates):
    ok=[c for c in candidates if c["missing"]==0]
    if not ok:return {"relative":None,"strict":None}
    best=max(c["selection_agreement"] for c in ok)
    choose=lambda cs:min(cs,key=lambda c:(c["K"],-c["selection_agreement"],c["id"]))["id"] if cs else None
    return {"relative":choose([c for c in ok if c["selection_agreement"]>=best-.002]),
            "strict":choose([c for c in ok if c["selection_agreement"]>=.999])}


@torch.no_grad()
def collect(model,orbit,words,device,states=False):
    outputs=[];hidden=[]
    for j in range(0,len(words),32):
        x=torch.as_tensor(words[j:j+32],device=device)
        logits=model(x)
        outputs.append(logits.argmax(-1).cpu().numpy())
        if states:hidden.append(orbit.last_state.cpu().numpy().copy())
    return np.concatenate(outputs),np.concatenate(hidden) if states else None


def evaluate_frozen(record,artifacts,naming,selection,test_words,truth,truth_start,outdir):
    ground_naming=scan(truth,naming,truth_start)
    ground_test={L:scan(truth,x,truth_start) for L,x in test_words.items()}
    for method,candidates in record["methods"].items():
        for c in candidates:
            artifact=artifacts[c["id"]];delta=artifact["delta"];start=artifact["start"]
            task_out,naming_report=name_readout(delta,start,naming,ground_naming)
            c["task_naming"]=naming_report
            c["task_verification"]=verify(delta,task_out,start,truth,truth_start)
            c["teacher_verification"]=verify(delta,artifact["teacher_readout"],start,truth,truth_start)
            if c["missing"]:
                c["task_verification"]["passed"]=False
                c["task_verification"]["missing_transition_count"]=c["missing"]
            c["tests"]={}
            for L,x in test_words.items():
                y=ground_test[L]
                task_pred=predictions(delta,task_out,start,x)
                teacher_pred=predictions(delta,artifact["teacher_readout"],start,x)
                c["tests"][str(L)]={"positions":int(y.size),"task_readout_errors":int((task_pred!=y).sum()),
                                    "teacher_readout_errors":int((teacher_pred!=y).sum())}
            np.savez_compressed(outdir/(c["id"]+"-readout.npz"),task_readout=task_out)
    return record


def run(group,seed,outdir,methods):
    from tools.scale_pipeline import build_model_for
    from zoology.mixers.tally_orbit import OrbitField
    from zoology.data.word_problems import build_group
    started=time.time();device="cuda"
    checkpoint=ROOT/f"checkpoints/orbit-gdp-{group}-lr3e-4-s{seed}.pt"
    model,vocab=build_model_for(group,device)
    model.load_state_dict(torch.load(checkpoint,map_location=device),strict=True)
    orbit=[m for m in model.modules() if isinstance(m,OrbitField)][0]
    nt=len(build_group(group)[1])+1
    words=lambda n,s:np.random.default_rng(s).integers(nt,size=(n,128),dtype=np.int64)
    training=words(1024,SEEDS["structure"]);naming=words(2048,SEEDS["naming"]);selection=words(256,SEEDS["selection"])
    directory=outdir/f"{group}-{seed}";directory.mkdir(parents=True,exist_ok=True)
    record={"group":group,"seed":seed,"checkpoint_sha256":sha(checkpoint),"protocol_sha256":sha(Path(__file__).with_name("PROTOCOL.md")),
            "source_sha256":sha(Path(__file__)),"seeds":SEEDS,"methods":{},"selection":{},"input_tokens":nt,"vocab":vocab}
    teacher_naming,_=collect(model,orbit,naming,device)
    teacher_selection,_=collect(model,orbit,selection,device)
    artifacts={}

    def add(method,key,delta,start,meta):
        delta=np.asarray(delta,dtype=np.int64)
        teacher_out,named=name_readout(delta,start,naming,teacher_naming)
        agree=float((predictions(delta,teacher_out,start,selection)==teacher_selection).mean())
        artifact={"delta":delta,"start":int(start),"teacher_readout":teacher_out}
        artifacts[key]=artifact
        path=directory/(key+".npz");np.savez_compressed(path,**artifact)
        c={"id":key,"K":delta.shape[1],"missing":int((delta<0).sum()),**meta,"teacher_naming":named,
           "selection_agreement":agree,"structure_file":path.name,"structure_sha256":sha(path)}
        record["methods"].setdefault(method,[]).append(c)
        print(group,seed,method,key,"K",c["K"],"missing",c["missing"],"agree",round(agree,6),flush=True)

    if "operator" in methods:
        begin=time.time();Q,spread,_=token_operators(model,orbit,nt,device);Q=Q.cpu()
        start=orbit.start.detach().double().cpu();start=start/start.norm()
        failures=[];hashes={}
        for index,tol in enumerate(np.logspace(-6,0,30)):
            result=recover_fast(Q,start,float(tol),8192)
            if result is None:failures.append({"tolerance":float(tol),"reason":"state cap"});continue
            reps,delta,_=result
            residual,gap=consistency(Q,reps,delta)
            if not residual<gap/2:
                failures.append({"tolerance":float(tol),"reason":"inconsistent","K":len(reps)});continue
            key=hashlib.sha256(delta.numpy().tobytes()).hexdigest()
            if key in hashes:
                hashes[key]["equivalent_tolerances"].append(float(tol));continue
            add("operator",f"operator-{index}",delta.numpy(),0,{"tolerance":float(tol),"residual":residual,"separation":gap,"equivalent_tolerances":[]})
            hashes[key]=record["methods"]["operator"][-1]
        record["operator_search"]={"failed_candidates":failures,"seconds":time.time()-begin,"token_constancy_error":spread}

    if "state" in methods:
        begin=time.time();_,hidden=collect(model,orbit,training,device,states=True)
        full=hidden.reshape(-1,hidden.shape[-1]);sample=full[np.linspace(0,len(full)-1,min(65536,len(full)),dtype=int)]
        start=orbit.start.detach().float().cpu().numpy();start=start/np.linalg.norm(start)
        counts={};radius_log=[]
        for radius in RADII:
            centers=leader(np.concatenate([start[None],sample]),radius)
            radius_log.append({"radius":radius,"K":None if centers is None else len(centers)})
            if centers is not None and len(centers) not in counts:counts[len(centers)]=centers
        print(group,seed,"state candidate counts",list(counts),flush=True)
        for K,centers in counts.items():
            for init_name,init,n_init in [("kmeans","k-means++",3),("leader",centers,1)]:
                with threadpool_limits(limits=4):
                    km=KMeans(n_clusters=K,init=init,n_init=n_init,max_iter=100,random_state=SEEDS["structure"],algorithm="lloyd").fit(sample)
                    assignments=km.predict(full).reshape(training.shape);j0=int(km.predict(start[None])[0])
                delta,meta=transition_votes(assignments,training,j0,K)
                add(init_name,f"{init_name}-{K}",delta,j0,{**meta,"inertia":float(km.inertia_),"iterations":int(km.n_iter_)})
        record["state_search"]={"radii":radius_log,"seconds":time.time()-begin,"observed_positions":int(full.shape[0]),"fitted_positions":len(sample)}

    if "blackbox" in methods:
        import tools.robust_extract as R
        R.CONF=0.
        teacher=R.ModelTeacher(model,device)
        fitted=R.extract(teacher,nt,selection,teacher_selection,faithful=False,dev=device,
                         rho_grid=(.02,.05,.1,.2,.3,.4,.5,.6),verbose=True)
        for index,c in enumerate(fitted["candidates"]):
            if c.get("K") is not None:
                add("blackbox",f"blackbox-{index}",c["delta"],c["j0"],{"rho":c["rho"],"missing":c["missing"],"transition_consistency":c["consistency"]})
        record["blackbox_search"]={"tokens":fitted["tokens"],"rows":fitted["rows"],"seconds":fitted["wall_s"],
                                  "omits_equivalence_queries":True}
    for method,candidates in record["methods"].items():record["selection"][method]=select(candidates)
    frozen=directory/"frozen-selection.json"
    frozen.write_text(json.dumps(record,indent=2)+'\n')

    from tools.synthetic_teachers import group_automaton
    truth,truth_start=group_automaton(group)
    test_words={L:np.random.default_rng(SEEDS["test"]+L).integers(nt,size=(64,L),dtype=np.int64) for L in (128,2048,32768)}
    record["frozen_selection_sha256"]=sha(frozen)
    evaluate_frozen(record,artifacts,naming,selection,test_words,truth,truth_start,directory)
    record["seconds"]=time.time()-started
    (directory/"report.json").write_text(json.dumps(record,indent=2)+'\n')
    for method,selection_record in record["selection"].items():
        for rule,key in selection_record.items():
            c=next((c for c in record["methods"][method] if c["id"]==key),None)
            print("RESULT",group,seed,method,rule,key,None if c is None else c["task_verification"],flush=True)
    return record


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--group",required=True);p.add_argument("--seed",type=int,required=True)
    p.add_argument("--methods",default="operator,state,blackbox");p.add_argument("--out",type=Path,default=Path(__file__).parent/"results/matched")
    args=p.parse_args();torch.set_num_threads(4)
    run(args.group,args.seed,args.out,args.methods.split(","))
