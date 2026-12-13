"""Verify frozen extracted machines and compare GRU and transport execution."""
import json
import argparse
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
import torch
import mechanism as M
from generality import OUT,data
from zoology.config import ModelConfig
from zoology.model import LanguageModel
from tools.permframe_certify import layer0_token_operators
from zoology.mixers.tally_orbit import prefix_operator_scan


def run(name):
    cp=OUT/f'{name}-certificate.json'
    if not cp.exists():
        subprocess.run([sys.executable,str(M.SOURCE/'tools/permframe_certify.py'),'--checkpoint',str(OUT/f'{name}.pt'),
          '--task','a5','--seed','23401','--frame','axis','--out',str(cp)],check=True)
    cert=json.loads(cp.read_text()); frozen_hash=M.sha(cp)
    rec={'name':name,'checkpoint_sha256':M.sha(OUT/f'{name}.pt'),'frozen_certificate_sha256':frozen_hash,
         'certified':cert.get('certified',False),'source_sha256':M.sha(Path(__file__))}
    if not rec['certified']:
        rec['reason']=cert.get('reason','no frame'); (OUT/f'{name}-evaluation.json').write_text(json.dumps(rec,indent=2)); return
    ck=torch.load(OUT/f'{name}.pt',map_location='cpu'); model=LanguageModel(ModelConfig(**ck['config']['model'])).cpu().eval()
    model.load_state_dict(ck['state_dict'])
    _,Q,s=layer0_token_operators(model,cert['tokens'])
    V=torch.tensor(cert['subspace'],dtype=torch.float64); P=torch.tensor(cert['frame'],dtype=torch.float64)
    perm=torch.tensor(cert['token_permutations']); signs=torch.tensor(cert['token_signs'],dtype=torch.float64)
    c0=torch.linalg.pinv(P)@(V.T@s)
    coords=[c0]; seen={tuple(c0.tolist()):0}; pending=deque([0]); rows=[]
    while pending:
        g=pending.popleft(); row=[]
        for a in range(len(perm)):
            c=torch.zeros_like(c0).scatter_add_(0,perm[a],coords[g]*signs[a]); key=tuple(c.tolist())
            if key not in seen: seen[key]=len(coords); coords.append(c); pending.append(len(coords)-1)
            row.append(seen[key])
        rows.append(row)
    delta=torch.tensor(rows).T; C=torch.stack(coords)@P.T@V.T
    # Task information enters after the finite transition graph is frozen.
    task=json.loads((OUT/f'{name}-task.json').read_text()); T=torch.tensor(task['transitions']); e=task['start']
    x,y=data(T,e,1024,128,23403); state=torch.zeros(len(x),dtype=torch.long)
    counts=torch.zeros(len(C),60,dtype=torch.long)
    for t in range(128):
        state=delta[x[:,t],state]; counts.index_put_((state,y[:,t]),torch.ones(len(x),dtype=torch.long),accumulate=True)
    output=counts.argmax(-1)
    proved=bool((output[delta]==T[:,output]).all()) and int(output[0])==e and bool((counts.sum(-1)>0).all())
    rec.update(states=len(C),proved=proved,transitions_checked=delta.numel(),start_correct=int(output[0])==e,
      readout_coverage=bool((counts.sum(-1)>0).all()),transition_errors=int((output[delta]!=T[:,output]).sum()))
    finite={'transitions':delta.tolist(),'readout':output.tolist(),'start':0,'task_sha256':M.sha(OUT/f'{name}-task.json'),
            'frozen_certificate_sha256':frozen_hash,'proved':proved}
    (OUT/f'{name}-machine.json').write_text(json.dumps(finite,indent=2))
    model=model.cuda(); q=Q.cuda(); st=s.cuda(); cc=C.cuda(); labels=output.cuda(); dt=delta.cuda()
    rec['lengths']={}
    for L in [128,2048,8192,32768]:
        x,y=data(T,e,64,L,23404); xx=x.cuda(); yy=y.cuda()
        state=st.expand(64,-1).clone(); g=torch.zeros(64,dtype=torch.long,device='cuda')
        with torch.no_grad():
            for lo in range(0,L,128):
                state=(prefix_operator_scan(q[xx[:,lo:lo+128]])[:,-1]@state.unsqueeze(-1)).squeeze(-1)
                for t in range(lo,min(L,lo+128)):g=dt[xx[:,t],g]
            transport=labels[torch.cdist(state,cc).argmin(-1)]
            neural=[]; tail=[]
            for j in range(64):
                pred=model(xx[j:j+1]).argmax(-1)
                neural.append(bool(pred[0,-1]==yy[j,-1])); tail.append(float((pred[0,-64:]==yy[j,-64:]).float().mean()))
        rec['lengths'][str(L)]={'transport_terminal_accuracy':float((transport==yy[:,-1]).double().mean()),
          'exact_terminal_accuracy':float((labels[g]==yy[:,-1]).double().mean()),
          'neural_terminal_accuracy':sum(neural)/64,'neural_tail64_accuracy':sum(tail)/64}
        print(name,L,rec['lengths'][str(L)],flush=True)
    assert M.sha(cp)==frozen_hash
    (OUT/f'{name}-evaluation.json').write_text(json.dumps(rec,indent=2)+'\n')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=OUT)
    args=parser.parse_args(); OUT=args.out
    torch.set_num_threads(4)
    for name in ['canonical','randomized','labels','generators']:run(name)
