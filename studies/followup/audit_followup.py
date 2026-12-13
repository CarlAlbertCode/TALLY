"""Independently replay relation failures and check active extraction exports."""
from pathlib import Path
import json
import sys
from collections import deque
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from studies.followup.relation_prediction import sha
from studies.rebuttal import mechanism as M
from tools.verify_finite_machine import verify
from tools.prove_all_lengths import task_transitions
HERE=Path(__file__).parent


def check_relations():
    checked=0;bounds=0;max_power_gap=0.;details=[]
    for folder in ('relations','curvature'):
        for path in sorted((HERE/'results'/folder).glob('*.json')):
            if 'predictions' in path.name:continue
            rec=json.loads(path.read_text())
            prediction=path.parent/rec['prediction_file'];assert sha(prediction)==rec['prediction_sha256']
            pred=json.loads(prediction.read_text());assert [v['word'] for v in pred['predictions']]==[v['word'] for v in rec['observations']]
            data=np.load(path.parent/rec['operators_file']);assert sha(path.parent/rec['operators_file'])==rec['operators_sha256']
            Q,start,T,_,_=M.prior.load(rec['task'],rec['seed']);Q=Q.numpy();T=T.numpy();start=start.numpy();C=data['prototypes']
            for i,obs in enumerate(rec['observations']):
                state=start.copy();first=None;expected=0;F=data['F'][i]
                for token in obs['word']:expected=int(T[token,expected])
                assert expected==0
                action=np.arange(T.shape[1])
                for token in obs['word']:action=T[token,action]
                np.testing.assert_array_equal(action,np.arange(T.shape[1]))
                limit=obs['first_wrong_endpoint'] or rec['cap_repetitions']
                for n in range(1,limit+1):
                    for token in obs['word']:state=Q[token]@state
                    readout=int(np.argmin(np.sum((C-state)**2,axis=1)))
                    if readout!=0:first=n;break
                assert first==obs['first_wrong_endpoint'],(path.name,obs['word'],first,obs['first_wrong_endpoint'])
                exact=np.linalg.matrix_power(F,limit)@start
                max_power_gap=max(max_power_gap,float(np.max(np.abs(exact-state))))
                if 'quadratic_prediction' in obs:
                    E=F-np.eye(len(start));rho=np.linalg.norm(F,2)
                    n=limit;approx=start+n*(E@start)+n*(n-1)/2*(E@E@start)
                    weight=sum((n-1-j)*(n-2-j)/2*rho**j for j in range(max(0,n-2)))
                    bound=weight*np.linalg.norm(E@E@E@start)
                    assert np.linalg.norm(exact-approx)<=bound+1e-9
                    bounds+=1
                checked+=1
            details.append({'file':path.name,'direct_token_replays':len(rec['observations'])})
    assert max_power_gap<1e-8,max_power_gap
    return {'direct_token_replays':checked,'quadratic_remainder_checks':bounds,'maximum_loop_power_gap':max_power_gap,'details':details}


def native_as_state_machine(data):
    delta,outputs=data['delta'],data['native_outputs']
    start=(int(data['start']),-1);states=[start];index={start:0};rows=[]
    pending=deque([start])
    while pending:
        state,_=pending.popleft();row=[]
        for token in range(len(delta)):
            pair=(int(delta[token,state]),int(outputs[token,state]))
            if pair not in index:index[pair]=len(states);states.append(pair);pending.append(pair)
            row.append(index[pair])
        rows.append(row)
    return np.array(rows,dtype=int).T,[label for _,label in states]


def diagnose_action(delta,start,truth,e):
    mapping={int(start):int(e)};pending=deque([int(start)])
    while pending:
        state=pending.popleft();task_state=mapping[state]
        for token in range(len(delta)):
            nxt=int(delta[token,state]);expected=int(truth[token,task_state])
            if nxt in mapping:
                if mapping[nxt]!=expected:
                    return {'consistent_task_map':False,'state':nxt,'conflicting_tasks':[mapping[nxt],expected]},None
            else:mapping[nxt]=expected;pending.append(nxt)
    labels=np.full(delta.shape[1],-1,dtype=int)
    for state,task in mapping.items():labels[state]=task
    check=verify(delta.tolist(),labels.tolist(),int(start),truth.tolist(),int(e))
    assert check['proved']
    return {'consistent_task_map':True,'reachable_states':len(mapping),'task_states':len(set(mapping.values()))},labels


def check_active():
    details=[]
    reports=sorted((HERE/'results/active').glob('*/report.json'))+sorted((HERE/'results/active_extended').glob('*/report.json'))
    for path in reports:
        rec=json.loads(path.read_text());directory=path.parent
        assert sha(directory/'frozen-selection.json')==rec['frozen_selection_sha256']
        truth,e=task_transitions(rec['group'])
        for candidate in rec['methods']['aalpy']:
            assert sha(directory/candidate['structure_file'])==candidate['structure_sha256']
            assert sha(directory/candidate['native_structure_file'])==candidate['native_structure_sha256']
            data=np.load(directory/candidate['structure_file']);native=np.load(directory/candidate['native_structure_file'])
            np.testing.assert_array_equal(data['delta'],native['delta']);np.testing.assert_array_equal(data['native_outputs'],native['native_outputs'])
            out=np.load(directory/(candidate['id']+'-readout.npz'))['task_readout']
            task=verify(data['delta'].tolist(),out.tolist(),int(data['start']),truth.tolist(),int(e))
            teacher=verify(data['delta'].tolist(),data['teacher_readout'].tolist(),int(data['start']),truth.tolist(),int(e))
            assert task['proved']==candidate['task_verification']['passed']
            assert teacher['proved']==candidate['teacher_verification']['passed']
            native_delta,native_readout=native_as_state_machine(native);native_readout[0]=int(e)
            native_check=verify(native_delta.tolist(),native_readout,0,truth.tolist(),int(e))
            assert native_check['proved']==candidate['native_verification']['passed']
            diagnostic,oracle_labels=diagnose_action(data['delta'],int(data['start']),truth,int(e))
            if oracle_labels is not None:
                reachable=oracle_labels>=0
                diagnostic.update(task_readout_unnamed=int((out[reachable]<0).sum()),
                                  task_readout_wrong=int(((out[reachable]>=0)&(out[reachable]!=oracle_labels[reachable])).sum()),
                                  prediction_readout_wrong_or_missing=int((data['teacher_readout'][reachable]!=oracle_labels[reachable]).sum()),
                                  native_edges_wrong=int((native['native_outputs'][:,reachable]!=oracle_labels[data['delta'][:,reachable]]).sum()))
            details.append({'group':rec['group'],'seed':rec['seed'],'id':candidate['id'],'states':candidate['K'],
                            'task_readout':task,'prediction_readout':teacher,'native_output':native_check,'posthoc_task_map_diagnostic':diagnostic})
    return {'cases':len(reports),'unique_checkpoints':len({(json.loads(p.read_text())['group'],json.loads(p.read_text())['seed']) for p in reports}),'hypotheses':len(details),'details':details}


if __name__=='__main__':
    torch.set_num_threads(2)
    result={'relations':check_relations(),'active':check_active()}
    (HERE/'results/independent-checks.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:{a:b for a,b in v.items() if a!='details'} for k,v in result.items()},indent=2))
