"""Scale the continuous defect while holding the recovered action fixed."""
import json
import argparse
from pathlib import Path
import numpy as np
import torch
from scipy.linalg import logm, expm
import mechanism as M


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path(__file__).parent/'results/intervention.json')
    args=parser.parse_args()
    torch.set_num_threads(4)
    Q,s,T,C,meta=M.load('a5',12311)
    cert=json.loads((M.SOURCE/'results/permframe/AXIS-a5-orbit-gdp-nh4-s12311.json').read_text())
    V=torch.tensor(cert['subspace'],dtype=torch.float64)
    P=torch.tensor(cert['frame'],dtype=torch.float64)
    perm=torch.tensor(cert['token_permutations'])
    signs=torch.tensor(cert['token_signs'],dtype=torch.float64)
    assert bool((signs==1).all()) and P.shape==(4,5)
    _,B=torch.linalg.eigh(torch.eye(5,dtype=torch.float64)-torch.ones(5,5,dtype=torch.float64)/5)
    B=B[:,1:]
    u,_,vh=torch.linalg.svd(P@B)
    W=V@u@vh
    eye=torch.eye(8,dtype=torch.float64)
    R=[]
    for p in perm:
        D=torch.zeros(5,5,dtype=torch.float64); D[p,torch.arange(5)]=1
        R.append(W@B.T@D@B@W.T+eye-W@W.T)
    R=torch.stack(R)
    u,_,vh=torch.linalg.svd(Q); O=u@vh
    logs=[]
    for r,o in zip(R,O):
        z=logm((r.T@o).numpy())
        assert np.max(np.abs(z.imag))<1e-10
        z=(z.real-z.real.T)/2
        assert np.max(np.abs(expm(z)-(r.T@o).numpy()))<1e-10
        logs.append(z)
    # Enumerate in the same order as the certificate transition table.
    coords=[None]*len(C); coords[0]=B@(W.T@s)
    frontier=[0]
    while frontier:
        g=frontier.pop()
        for a,p in enumerate(perm):
            h=int(T[a,g])
            if coords[h] is None:
                coords[h]=torch.zeros(5,dtype=torch.float64).scatter_(0,p,coords[g]); frontier.append(h)
    exactC=torch.stack(coords)@B@W.T+(eye-W@W.T)@s
    gap=torch.cdist(exactC,exactC)+torch.eye(len(C))*1e6
    out={'checkpoint':meta,'polar_change':float((O-Q).norm(dim=(-1,-2)).max()),
         'exact_realization_orthogonality':float((R.transpose(-1,-2)@R-eye).norm(dim=(-1,-2)).max()),
         'realization_to_learned_distance':float((O-R).norm(dim=(-1,-2)).max()),
         'margin':float(gap.min()/2),'source_sha256':M.sha(Path(__file__)),'arms':{}}
    for eta in [0.,.5,1.,2.]:
        ops=torch.stack([r@torch.from_numpy(expm(eta*z)) for r,z in zip(R,logs)])
        if eta==1: assert float((ops-O).abs().max())<1e-10
        q,ss,t,c=[x.cuda() for x in (ops,s,T,exactC)]
        pred=M.moments(q,ss,t,c); obs=M.simulate(q,ss,t,c)
        for L,v in zip(M.LENGTHS,pred): obs[str(L)]['predicted_mse']=v
        out['arms'][str(eta)]=obs
        print(eta,[(L,round(obs[str(L)]['mse'],6),obs[str(L)]['accuracy']) for L in M.LENGTHS],flush=True)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__': main()
