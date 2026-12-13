import itertools
import json
import numpy as np
import torch
from studies.rebuttal import mechanism as M


def test_weighted_moments_match_exhaustive_words(monkeypatch):
    monkeypatch.setattr(M,"LENGTHS",[1,2,3])
    angles=[.17,-.23]
    Q=torch.tensor([[[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]] for a in angles],dtype=torch.float64)
    start=torch.tensor([1.,0.],dtype=torch.float64)
    T=torch.tensor([[1,0],[0,1]])
    C=torch.tensor([[1.,0.],[-1.,0.]],dtype=torch.float64)
    p=[.2,.8];pred=M.moments(Q,start,T,C,p)
    for length,expected in zip(M.LENGTHS,pred):
        measured=0.
        for word in itertools.product(range(2),repeat=length):
            state=start;g=0;prob=1.
            for a in word:state=Q[a]@state;g=int(T[a,g]);prob*=p[a]
            measured+=prob*float((state-C[g]).square().sum())
        assert abs(measured-expected)<1e-12


def test_original_intervention_realization_parity():
    Q,s,T,C,_=M.prior.load("a5",12311)
    cert=json.loads((M.ROOT/"results/permframe/AXIS-a5-orbit-gdp-nh4-s12311.json").read_text())
    R,logs,exactC,meta=M.exact_realization(Q,s,T,cert)
    V=np.array(cert["subspace"]);P=np.array(cert["frame"])
    _,B=np.linalg.eigh(np.eye(5)-np.ones((5,5))/5);B=B[:,1:]
    u,_,vh=np.linalg.svd(P@B);W=V@u@vh
    original=[]
    for p in cert["token_permutations"]:
        D=np.zeros((5,5));D[p,np.arange(5)]=1
        original.append(W@B.T@D@B@W.T+np.eye(8)-W@W.T)
    assert np.max(np.abs(R-np.stack(original)))<1e-12
    assert meta["orbit_residual"]<1e-12
    assert torch.equal(exactC[0],s)


def test_s5_orientation_and_orbit():
    Q,s,T,C,_=M.prior.load("s5",12311)
    cert=json.loads((M.ROOT/"results/permframe/AXIS-s5-orbit-gdp-nh4-s12311.json").read_text())
    R,logs,exactC,meta=M.exact_realization(Q,s,T,cert)
    assert meta["orientation_extension"]
    assert np.max(np.abs(np.linalg.det(R)-1))<1e-12
    assert meta["orbit_residual"]<1e-12
    for a in range(len(R)):
        assert np.max(np.abs(exactC.numpy()@R[a].T-exactC.numpy()[T[a]]))<1e-12
