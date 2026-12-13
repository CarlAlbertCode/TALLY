"""Run AALpy L* and its state-prefix equivalence oracle on frozen networks."""
import argparse
from collections import deque
import importlib.metadata
import inspect
import itertools
import json
from pathlib import Path
import random
import sys
import time
import numpy as np
import torch
from aalpy.base import SUL
from aalpy.learning_algs import run_Lstar
from aalpy.oracles import StatePrefixEqOracle

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from studies.rebuttal import matched_extraction as M
HERE=Path(__file__).parent

class BudgetExceeded(Exception):pass


class NetworkSUL(SUL):
    def __init__(self,model,alphabet,seconds=300,positions=2000000):
        super().__init__();self.model=model;self.alphabet=alphabet;self.cache={};self.word=()
        self.deadline=time.monotonic()+seconds;self.limit=positions
        self.logical_positions=0;self.physical_positions=0;self.forward_calls=0;self.observed_words=0
        self.conflicts=0

    def budget(self):
        if time.monotonic()>self.deadline:raise BudgetExceeded('wall time')
        if self.logical_positions>=self.limit:raise BudgetExceeded('logical input positions')

    @torch.no_grad()
    def fill(self,word):
        self.budget()
        if word in self.cache:return
        extensions=[()]+[(a,) for a in self.alphabet]+list(itertools.product(self.alphabet,repeat=2))
        requested=[word+s for s in extensions if word+s not in self.cache]
        for offset in range(0,len(requested),32):
            batch=requested[offset:offset+32]
            logical=sum(map(len,batch))
            if self.logical_positions+logical>self.limit:raise BudgetExceeded('logical input positions')
            length=max(128,128*((max(map(len,batch))+127)//128))
            x=np.zeros((32,length),dtype=np.int64)
            for i,w in enumerate(batch):x[i,:len(w)]=w
            outputs=self.model(torch.as_tensor(x,device='cuda')).argmax(-1).cpu().numpy()
            self.forward_calls+=1;self.logical_positions+=logical;self.physical_positions+=x.size;self.observed_words+=len(batch)
            for i,w in enumerate(batch):
                for j in range(1,len(w)+1):
                    key=w[:j];value=int(outputs[i,j-1])
                    if key in self.cache and self.cache[key]!=value:
                        self.conflicts+=1
                        raise RuntimeError(f'inconsistent repeated neural query: {key}')
                    self.cache[key]=value

    def query(self,word):
        word=tuple(word);self.budget()
        if not word:return []
        self.fill(word);self.num_queries+=1;self.num_steps+=len(word)
        return [self.cache[word[:j]] for j in range(1,len(word)+1)]

    def pre(self):self.word=()
    def post(self):pass
    def step(self,letter):
        if letter is None:raise ValueError('the Mealy interface has no empty output')
        self.word+=(letter,);self.fill(self.word);return self.cache[self.word]

    def stats(self):
        return {k:getattr(self,k) for k in ('logical_positions','physical_positions','forward_calls','observed_words','conflicts')}


def export_hypothesis(hypothesis,alphabet):
    index={s:i for i,s in enumerate(hypothesis.states)}
    delta=np.array([[index[s.transitions[a]] for s in hypothesis.states] for a in alphabet],dtype=np.int64)
    native=np.array([[s.output_fun[a] for s in hypothesis.states] for a in alphabet],dtype=np.int64)
    return {'delta':delta,'start':index[hypothesis.initial_state],'native_outputs':native}


class RecordedOracle(StatePrefixEqOracle):
    def __init__(self,alphabet,sul,directory):
        super().__init__(alphabet,sul,walks_per_state=25,walk_len=12)
        self.directory=directory;self.records=[];self.artifacts={};self.network=sul

    def find_cex(self,hypothesis):
        self.network.budget()
        if len(hypothesis.states)>8192:raise BudgetExceeded('hypothesis state cap')
        key=f'aalpy-{len(self.records)+1}'
        artifact=export_hypothesis(hypothesis,self.alphabet);self.artifacts[key]=artifact
        path=self.directory/(key+'-native.npz');np.savez_compressed(path,**artifact)
        entry={'id':key,'K':len(hypothesis.states),'missing':0,'structure_file':key+'.npz',
               'native_structure_file':path.name,'native_structure_sha256':M.sha(path),'queries_before':self.network.stats()}
        self.records.append(entry)
        print('ACTIVE',key,'states',entry['K'],'positions',self.network.logical_positions,flush=True)
        begun=time.monotonic()
        try:
            cex=super().find_cex(hypothesis)
            entry['counterexample']=None if cex is None else list(cex)
            return cex
        except BudgetExceeded as error:
            entry['equivalence_stopped']=str(error);raise
        finally:
            entry['equivalence_seconds']=time.monotonic()-begun;entry['queries_after']=self.network.stats()
            (self.directory/'learning-progress.json').write_text(json.dumps(self.records,indent=2)+'\n')


def verify_native(delta,outputs,start,truth,e):
    seen={(int(start),int(e))};pending=deque([(int(start),int(e),())]);edges=0
    while pending:
        s,g,word=pending.popleft()
        for a in range(len(delta)):
            h,y=int(delta[a,s]),int(truth[a,g]);edges+=1
            if int(outputs[a,s])!=y:return {'passed':False,'word':list(word+(a,)),'predicted':int(outputs[a,s]),'expected':y}
            pair=(h,y)
            if pair not in seen:seen.add(pair);pending.append((h,y,word+(a,)))
            if len(seen)>2000000:return {'passed':False,'reason':'pair cap'}
    return {'passed':True,'reachable_pairs':len(seen),'transitions_checked':edges}


def run(group,seed,out):
    from tools.scale_pipeline import build_model_for
    from zoology.mixers.tally_orbit import OrbitField
    from zoology.data.word_problems import build_group
    directory=out/f'{group}-{seed}';directory.mkdir(parents=True,exist_ok=True)
    checkpoint=ROOT/f'checkpoints/orbit-gdp-{group}-lr3e-4-s{seed}.pt'
    model,vocab=build_model_for(group,'cuda');model.load_state_dict(torch.load(checkpoint,map_location='cuda'),strict=True);model.eval()
    orbit=[m for m in model.modules() if isinstance(m,OrbitField)][0]
    nt=len(build_group(group)[1])+1;alphabet=list(range(nt))
    words=lambda n,s:np.random.default_rng(s).integers(nt,size=(n,128),dtype=np.int64)
    naming=words(2048,M.SEEDS['naming']);selection=words(256,M.SEEDS['selection'])
    teacher_naming,_=M.collect(model,orbit,naming,'cuda');teacher_selection,_=M.collect(model,orbit,selection,'cuda')
    validation=NetworkSUL(model,alphabet)
    for i in range(32):
        w=tuple(naming[i,:i+1].tolist())
        got=validation.query(w)
        assert got==teacher_naming[i,:i+1].tolist(),(group,seed,i,'adapter parity')
    sul=NetworkSUL(model,alphabet);oracle=RecordedOracle(alphabet,sul,directory)
    random.seed(2026110701);begun=time.monotonic();info=None;returned=None
    try:
        returned,info=run_Lstar(alphabet,sul,oracle,'mealy',max_learning_rounds=10,return_data=True,print_level=0)
        reason='no counterexample found' if oracle.records[-1].get('counterexample') is None else 'learning round cap'
    except BudgetExceeded as error:reason=str(error)
    elapsed=time.monotonic()-begun
    record={'group':group,'seed':seed,'checkpoint_sha256':M.sha(checkpoint),'protocol_sha256':M.sha(HERE/'PROTOCOL.md'),
            'source_sha256':M.sha(Path(__file__)),'aalpy_version':importlib.metadata.version('aalpy'),
            'library_source_sha256':{p.name:M.sha(p) for p in [Path(inspect.getfile(run_Lstar)),Path(inspect.getfile(StatePrefixEqOracle))]},
            'adapter_parity_words':32,'termination':reason,'seconds_learning':elapsed,'queries':sul.stats(),
            'library_info':info,'methods':{'aalpy':oracle.records},'selection':{},'native_last_id':oracle.records[-1]['id'] if oracle.records else None}
    for c in oracle.records:
        artifact=oracle.artifacts[c['id']];delta,start=artifact['delta'],artifact['start']
        teacher_out,named=M.name_readout(delta,start,naming,teacher_naming)
        artifact['teacher_readout']=teacher_out
        np.savez_compressed(directory/c['structure_file'],**artifact)
        c.update(structure_sha256=M.sha(directory/c['structure_file']),teacher_naming=named,
                 selection_agreement=float((M.predictions(delta,teacher_out,start,selection)==teacher_selection).mean()))
    record['selection']['aalpy']=M.select(oracle.records)
    frozen=directory/'frozen-selection.json';frozen.write_text(json.dumps(record,indent=2)+'\n')
    record['frozen_selection_sha256']=M.sha(frozen)
    from tools.synthetic_teachers import group_automaton
    truth,e=group_automaton(group)
    test_words={L:np.random.default_rng(M.SEEDS['test']+L).integers(nt,size=(64,L),dtype=np.int64) for L in (128,2048,32768)}
    M.evaluate_frozen(record,oracle.artifacts,naming,selection,test_words,truth,e,directory)
    for c in oracle.records:
        artifact=oracle.artifacts[c['id']]
        c['native_verification']=verify_native(artifact['delta'],artifact['native_outputs'],artifact['start'],truth,e)
        if c.get('counterexample'):
            word=c['counterexample'];g=e;s=artifact['start'];pred=None
            for a in word:pred=int(artifact['native_outputs'][a,s]);s=int(artifact['delta'][a,s]);g=int(truth[a,g])
            c['counterexample_audit']={'expected_task':g,'neural_output':sul.cache[tuple(word)],'hypothesis_output':pred}
    (directory/'report.json').write_text(json.dumps(record,indent=2)+'\n')
    print('RESULT',group,seed,reason,'rounds',len(oracle.records),'selected',record['selection'],'seconds',round(elapsed,2),flush=True)
    for c in oracle.records:print(c['id'],'K',c['K'],'native',c['native_verification']['passed'],'labels',c['task_verification']['passed'],'predictions',c['teacher_verification']['passed'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--group');p.add_argument('--seed',type=int)
    p.add_argument('--out',type=Path,default=HERE/'results/active');a=p.parse_args();torch.set_num_threads(4)
    cohort=[(a.group,a.seed)] if a.group else [(g,s) for g in ('a5','a6','a7') for s in (12301,12302,12303)]
    for group,seed in cohort:
        if (a.out/f'{group}-{seed}/report.json').exists():continue
        run(group,seed,a.out)
