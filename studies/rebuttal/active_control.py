"""Separate active transport error from motion in its complementary subspace."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from scipy.linalg import logm,expm
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from studies.rebuttal import mechanism as M

torch.set_num_threads(4)
for task in ("a5","s5"):
    Q,s,T,C,meta=M.prior.load(task,12311)
    cert=json.loads((ROOT/f"results/permframe/AXIS-{task}-orbit-gdp-nh4-s12311.json").read_text())
    R,_,exactC,construction=M.exact_realization(Q,s,T,cert)
    V=np.array(cert["subspace"])
    active=np.stack([V.T@q.numpy()@V for q in Q])
    u,_,vh=np.linalg.svd(active);O=u@vh
    Ra=np.stack([V.T@r@V for r in R])
    logs=[]
    for r,o in zip(Ra,O):
        z=logm(r.T@o)
        assert np.max(np.abs(z.imag))<1e-9
        z=(z.real-z.real.T)/2
        assert np.max(np.abs(r@expm(z)-o))<1e-9
        logs.append(z)
    ss=torch.tensor(V.T@s.numpy(),dtype=torch.float64)
    cc=torch.tensor(exactC.numpy()@V,dtype=torch.float64)
    record={"task":task,"seed":12311,"checkpoint":meta,"arms":{},"source_sha256":M.prior.sha(Path(__file__)),
            "compressed_polar_change":float(np.linalg.norm(O-active,axis=(1,2)).max()),
            "subspace_leakage":float(np.linalg.norm((np.eye(len(s))-V@V.T)@Q.numpy()@V,axis=(1,2)).max()),
            "active_defect":float(np.linalg.norm(O-Ra,axis=(1,2)).max())}
    for eta in (0.,.5,1.,2.):
        ops=torch.tensor(np.stack([r@expm(eta*z) for r,z in zip(Ra,logs)]),dtype=torch.float64)
        q,start,t,c=[v.cuda() for v in (ops,ss,T,cc)]
        pred=M.moments(q,start,t,c,np.ones(len(q))/len(q))
        out=Path(__file__).parent/'results'
        prediction=out/f"active-prediction-{task}-eta{eta}.json"
        prediction.write_text(json.dumps({"mse":pred,"lengths":M.LENGTHS},indent=2)+'\n')
        obs=M.simulate(q,start,t,c,np.ones(len(q))/len(q))
        for L,v in zip(M.LENGTHS,pred):obs[str(L)]["predicted_mse"]=v
        horizon=next((L for L in M.LENGTHS if obs[str(L)]["accuracy"]<.9),None)
        record["arms"][str(eta)]={"observations":obs,"first_below_90":horizon,"prediction_sha256":M.prior.sha(prediction)}
        print(task,eta,horizon,flush=True)
    (out/f"active-control-{task}.json").write_text(json.dumps(record,indent=2)+'\n')
