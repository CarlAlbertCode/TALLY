"""Independently check every exported revision candidate and selected readout."""
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.verify_finite_machine import verify as independent
from tools.prove_all_lengths import task_transitions
from studies.rebuttal.matched_extraction import sha
HERE=Path(__file__).parent


def check(delta,out,start,truth,e):
    if np.any(delta<0):
        K=delta.shape[1]
        delta=np.concatenate([np.where(delta<0,K,delta),np.full((len(delta),1),K)],axis=1)
        out=np.r_[out,-1]
    try:return independent(delta.tolist(),out.tolist(),int(start),truth.tolist(),int(e))
    except ValueError as error:return {'proved':False,'reason':str(error)}


def main():
    results=[];export=ROOT/'verification/revision';export.mkdir(exist_ok=True)
    reports=sorted((HERE/'results/matched').glob('*/report.json'))+sorted((HERE/'results/completion').glob('*/report.json'))
    for path in reports:
        rec=json.loads(path.read_text());directory=path.parent
        frozen=directory/'frozen-selection.json'
        assert sha(frozen)==rec['frozen_selection_sha256']
        frozen_record=json.loads(frozen.read_text())
        assert frozen_record['selection']==rec['selection']
        truth,e=task_transitions(rec['group'])
        for method,candidates in rec['methods'].items():
            for c in candidates:
                assert sha(directory/c['structure_file'])==c['structure_sha256']
                data=np.load(directory/c['structure_file'])
                delta=data['delta'];start=int(data['start'])
                task_out=np.load(directory/(c['id']+'-readout.npz'))['task_readout']
                actual=check(delta,task_out,start,truth,e)
                expected=c['task_verification']['passed']
                if c['missing']:assert not expected
                else:assert actual['proved']==expected,(rec['group'],rec['seed'],c['id'],actual)
                teacher=check(delta,data['teacher_readout'],start,truth,e)
                assert teacher['proved']==c['teacher_verification']['passed']
                selected=c['id'] in rec['selection'][method].values()
                results.append({'group':rec['group'],'seed':rec['seed'],'method':method,'candidate':c['id'],
                                'selected':selected,'task_readout':actual,'teacher_readout':teacher})
                if selected:
                    machine={'token_table':delta.tolist(),'readout':task_out.tolist(),'start_state':start,
                             'checkpoint_sha256':rec['checkpoint_sha256'],'structure_sha256':c['structure_sha256'],
                             'task':rec['group'],'readout_source':'shared short task labels','verification':actual}
                    (export/f"{rec['group']}-{rec['seed']}-{c['id']}.json").write_text(json.dumps(machine,separators=(',',':'))+'\n')
                if actual['proved']:
                    corrupt=task_out.copy();corrupt[start]=(int(corrupt[start])+1)%truth.shape[1]
                    assert not check(delta,corrupt,start,truth,e)['proved']
    products=[]
    for path in sorted((HERE/'results/reproductions').glob('a5xz7-*-diagnostic.json')):
        rec=json.loads(path.read_text());data=np.load(path.with_suffix('.npz'))
        assert sha(path.with_suffix('.npz'))==rec['structure_sha256']
        out=np.load(path.with_name(path.stem+'-readout.npz'))['readout'];truth,e=task_transitions('a5xz7')
        result=check(data['delta'],out,int(data['start']),truth,e)
        assert result['proved']==rec['verification']['passed']
        products.append({'checkpoint':path.name,'verification':result})
        machine={'token_table':data['delta'].tolist(),'readout':out.tolist(),'start_state':int(data['start']),
                 'task':'a5xz7','checkpoint_sha256':rec['checkpoint_sha256'],'verification':result}
        (export/path.name).write_text(json.dumps(machine,separators=(',',':'))+'\n')
    summary={'comparison_cases':len(reports),'unique_comparison_checkpoints':len({(json.loads(p.read_text())['group'],json.loads(p.read_text())['seed']) for p in reports}),'candidates_checked':len(results),
             'candidate_task_proofs':sum(v['task_readout']['proved'] for v in results),
             'selected_task_proofs':sum(v['selected'] and v['task_readout']['proved'] for v in results),
             'products':products,'details':results}
    (HERE/'results/independent-checks.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='details'},indent=2))

if __name__=='__main__':main()
