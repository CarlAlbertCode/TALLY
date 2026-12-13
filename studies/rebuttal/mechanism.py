"""Replicate defect interventions with a fixed exact orbit and readout."""
import argparse
from collections import deque
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import expm, logm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "studies/execution_defect"))
sys.path.insert(0, str(ROOT))
import mechanism as prior
from zoology.mixers.tally_orbit import prefix_operator_scan

LENGTHS = prior.LENGTHS


def exact_realization(Q, start, T, cert):
    V = np.asarray(cert["subspace"])
    P = np.asarray(cert["frame"])
    perms = np.asarray(cert["token_permutations"], dtype=int)
    signs = np.asarray(cert["token_signs"])
    m, d, rank = P.shape[1], Q.shape[-1], P.shape[0]
    D = np.zeros((len(perms), m, m))
    for a in range(len(D)):
        D[a, perms[a], np.arange(m)] = signs[a]
    elements = [np.eye(m)]; seen = {tuple(elements[0].ravel())}
    for g in elements:
        for a in D:
            h = a @ g; key = tuple(h.ravel())
            if key not in seen:
                seen.add(key); elements.append(h)
                if len(elements) > 8192:
                    raise ValueError("finite action exceeded cap")
    gram = sum(g.T @ P.T @ P @ g for g in elements) / len(elements)
    eig, vec = np.linalg.eigh(gram)
    B = vec[:, -rank:]
    invariance = max(np.linalg.norm(a @ B - B @ (B.T @ a @ B)) for a in D)
    if invariance > 1e-9:
        raise ValueError(f"selected subspace not invariant: {invariance}")
    u, _, vh = np.linalg.svd(P @ B)
    W = V @ u @ vh
    active = np.stack([B.T @ a @ B for a in D])
    det = np.rint(np.linalg.det(active))
    complement = np.eye(d) - W @ W.T
    extension = np.zeros((d, d))
    if np.any(det < 0):
        # The sign representation keeps the complete transport orientation preserving.
        activity = sum(complement @ (np.eye(d) - q.numpy()) @ complement
                       for q, sign in zip(Q, det) if sign < 0)
        _, vectors = np.linalg.eigh((activity + activity.T) / 2)
        v = complement @ vectors[:, -1]; v /= np.linalg.norm(v)
        extension = np.outer(v, v)
    R = np.stack([W @ a @ W.T + complement + (sign - 1) * extension
                  for a, sign in zip(active, det)])
    U, _, Vh = np.linalg.svd(Q.numpy()); O = U @ Vh
    logs = []
    for r, o in zip(R, O):
        z = logm(r.T @ o)
        if np.max(np.abs(z.imag)) > 1e-7:
            raise ValueError("relative rotation has no stable real principal logarithm")
        z = (z.real - z.real.T) / 2
        if np.max(np.abs(expm(z) - r.T @ o)) > 1e-8:
            raise ValueError("rotation logarithm reconstruction failed")
        logs.append(z)
    C = np.empty((T.shape[1], d)); C[0] = start.numpy()
    visited = {0}; pending = deque([0])
    while pending:
        g = pending.popleft()
        for a in range(len(R)):
            h = int(T[a, g])
            if h not in visited:
                C[h] = R[a] @ C[g]; visited.add(h); pending.append(h)
    residual = max(np.max(np.linalg.norm(C @ r.T - C[T[a]], axis=1))
                   for a, r in enumerate(R))
    if len(visited) != len(C) or residual > 1e-8:
        raise ValueError(f"exact orbit inconsistent: {residual}")
    meta = {"rank": rank, "axes": m, "finite_action_order": len(elements),
            "gram_eigenvalues": eig.tolist(), "invariant_subspace_residual": invariance,
            "orientation_extension": bool(np.any(det < 0)),
            "orbit_residual": residual,
            "polar_change": float(np.linalg.norm(O - Q.numpy(), axis=(1,2)).max()),
            "orthogonality_residual": float(np.linalg.norm(R.transpose(0,2,1) @ R - np.eye(d), axis=(1,2)).max()),
            "operator_defect": float(np.linalg.norm(O - R, axis=(1,2)).max()),
            "active_operator_defect": float(np.linalg.norm((O - R) @ W, axis=(1,2)).max()),
            "complement_start_norm": float(np.linalg.norm(complement @ start.numpy())),
            "log_reconstruction_error": float(max(np.max(np.abs(r @ expm(z) - o)) for r,z,o in zip(R,logs,O)))}
    return R, np.stack(logs), torch.tensor(C, dtype=torch.float64), meta


def moments(Q, start, T, C, probabilities):
    A,d = Q.shape[:2]; K = len(C); dev = Q.device
    B = torch.zeros(K,d,K,d,dtype=Q.dtype,device=dev)
    U = torch.zeros(K,K,dtype=Q.dtype,device=dev)
    ix = torch.arange(K,device=dev)
    for a,p in enumerate(probabilities):
        B[T[a],:,ix,:] += p * Q[a]
        U[T[a],ix] += p
    B = B.reshape(K*d,K*d)
    N = sum(p * torch.kron(q.contiguous(),q.contiguous()) for p,q in zip(probabilities,Q))
    m = torch.zeros(K,d,dtype=Q.dtype,device=dev); m[0] = start; m = m.flatten()
    pi = torch.zeros(K,dtype=Q.dtype,device=dev); pi[0] = 1
    S = torch.outer(start,start).flatten()
    powers = []
    for j in range(max(LENGTHS).bit_length()):
        powers.append((B,U,N))
        if j+1 < max(LENGTHS).bit_length():
            B=B@B; U=U@U; N=N@N
    result = []
    for length in LENGTHS:
        mm,pp,ss = m,pi,S
        for j,(b,u,n) in enumerate(powers):
            if (length>>j)&1:
                mm=b@mm; pp=u@pp; ss=n@ss
        result.append(float(torch.trace(ss.reshape(d,d))-2*(C*mm.reshape(K,d)).sum()+(pp*C.square().sum(-1)).sum()))
    return result


def simulate(Q,start,T,C,probabilities,nseq=256):
    rng = torch.Generator().manual_seed(20260922)
    A = len(Q)
    if np.allclose(probabilities, np.ones(A)/A):
        ids = torch.randint(A,(nseq,max(LENGTHS)),generator=rng)
    else:
        ids = torch.multinomial(torch.tensor(probabilities),nseq*max(LENGTHS),replacement=True,generator=rng).reshape(nseq,-1)
    ids = ids.to(Q.device)
    state = start.expand(nseq,-1).clone()
    g = torch.zeros(nseq,dtype=torch.long,device=Q.device)
    observations = {}; offset = 0
    for length in LENGTHS:
        while offset < length:
            end = min(offset+128,length)
            state = (prefix_operator_scan(Q[ids[:,offset:end]])[:,-1] @ state.unsqueeze(-1)).squeeze(-1)
            for t in range(offset,end):
                g = T[ids[:,t],g]
            offset = end
        errors = (state-C[g]).square().sum(-1)
        pred = torch.cdist(state,C).argmin(-1)
        observations[str(length)] = {"mse":float(errors.mean()),"mse_se":float(errors.std()/nseq**.5),
                                    "accuracy":float((pred==g).double().mean()),"nseq":nseq}
    return observations


def repeated_relation(Q,start,T,C):
    # Find a nonidentity token with a nontrivial finite order.
    relation = None
    for a in range(len(Q)):
        g=0
        for n in range(1,257):
            g=int(T[a,g])
            if g == 0:
                if n>1: relation=[a]*n
                break
        if relation is not None: break
    if relation is None: raise ValueError("no nontrivial single-generator relation")
    product=torch.eye(Q.shape[-1],dtype=Q.dtype,device=Q.device)
    for a in relation: product=Q[a]@product
    state=start.clone(); values={}; count=0
    for repetitions in LENGTHS:
        for _ in range(count,repetitions): state=product@state
        count=repetitions
        predicted=torch.linalg.matrix_power(product,repetitions)@start
        values[str(repetitions)]={"tokens":repetitions*len(relation),
             "mse":float((state-C[0]).square().sum()),
             "predicted_mse":float((predicted-C[0]).square().sum()),
             "accuracy":int(torch.cdist(state[None],C).argmin()==0)}
    return {"relation":relation,"observations":values}


def run(task,seed,out,preflight=False):
    started=time.time()
    Q,start,T,C,meta=prior.load(task,seed)
    cert=json.loads((ROOT/f"results/permframe/AXIS-{task}-orbit-gdp-nh4-s{seed}.json").read_text())
    R,logs,exactC,construction=exact_realization(Q,start,T,cert)
    record={"task":task,"seed":seed,"checkpoint":meta,"construction":construction,
            "source_sha256":prior.sha(Path(__file__)),"protocol_sha256":prior.sha(Path(__file__).with_name("PROTOCOL.md")),
            "arms":{},"precision":"float32 learned operators, float64 propagation"}
    if preflight:
        print(task,seed,json.dumps(construction),flush=True); return record
    out.mkdir(parents=True,exist_ok=True)
    destination=out/f"mechanism-{task}-{seed}.json"
    probabilities=np.ones(len(Q))/len(Q)
    for eta in [0.,.5,1.,2.]:
        ops=torch.tensor(np.stack([r@expm(eta*z) for r,z in zip(R,logs)]),dtype=torch.float64)
        q,s,t,c=[x.cuda() for x in (ops,start,T,exactC)]
        predicted=moments(q,s,t,c,probabilities)
        prediction_file=out/f"prediction-{task}-{seed}-eta{eta}.json"
        prediction_file.write_text(json.dumps({"mse":predicted,"lengths":LENGTHS,"eta":eta,"checkpoint":meta},indent=2)+'\n')
        observed=simulate(q,s,t,c,probabilities)
        slope,intercept=np.polyfit(LENGTHS[:4],predicted[:4],1)
        for length,value in zip(LENGTHS,predicted):
            observed[str(length)].update(predicted_mse=value,diffusion_prediction=float(intercept+slope*length))
        horizon=next((L for L in LENGTHS if observed[str(L)]["accuracy"]<.9),None)
        record["arms"][str(eta)]={"observations":observed,"first_below_90":horizon,"right_censored":horizon is None,
           "relative_prediction_file":prediction_file.name,"prediction_sha256":prior.sha(prediction_file)}
        destination.write_text(json.dumps(record,indent=2)+'\n')
        print(task,seed,"eta",eta,"horizon",horizon,"seconds",round(time.time()-started,1),flush=True)
    if seed==12311:
        p=np.arange(1,len(Q)+1,dtype=float);p/=p.sum()
        q,s,t,c=[x.cuda() for x in (Q,start,T,C)]
        predicted=moments(q,s,t,c,p)
        prediction_file=out/f"prediction-{task}-{seed}-biased.json"
        prediction_file.write_text(json.dumps({"mse":predicted,"probabilities":p.tolist()},indent=2)+'\n')
        observed=simulate(q,s,t,c,p)
        for length,value in zip(LENGTHS,predicted):observed[str(length)]["predicted_mse"]=value
        record["biased_iid"]={"probabilities":p.tolist(),"observations":observed,"prediction_sha256":prior.sha(prediction_file)}
        record["repeated_relation"]=repeated_relation(q,s,t,c)
    record["seconds"]=time.time()-started
    destination.write_text(json.dumps(record,indent=2)+'\n')
    return record


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--preflight",action="store_true");p.add_argument("--task");p.add_argument("--seed",type=int)
    p.add_argument("--out",type=Path,default=Path(__file__).parent/"results")
    args=p.parse_args();torch.set_num_threads(4)
    cohort=[(args.task,args.seed)] if args.task else [(t,s) for t in ("a5","s5") for s in (12311,12312,12313)]
    for task,seed in cohort:
        try:run(task,seed,args.out,args.preflight)
        except Exception as e:
            if args.preflight:raise
            args.out.mkdir(parents=True,exist_ok=True)
            (args.out/f"mechanism-{task}-{seed}-failure.json").write_text(json.dumps({"task":task,"seed":seed,"error":repr(e)},indent=2)+'\n')
            raise
