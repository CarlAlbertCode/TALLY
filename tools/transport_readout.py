"""Read the answer directly off the exactly executed transport state, by nearest prototype."""
import argparse
import json
import pathlib
import sys
import time

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from permframe import act_signed, compose_prefix_signed  # noqa: E402


def exact_states(ids, perms, signs, P, s0, chunk=1 << 16):
    """(B, L) token ids -> (B, L, r) exact transport states in subspace coordinates, composed chunk by chunk."""
    out, carry, carry_s = [], None, None
    for lo in range(0, ids.shape[1], chunk):
        idx = ids[:, lo:lo + chunk]
        prefix, psign = compose_prefix_signed(perms[idx], signs[idx])
        if carry is not None:
            older = carry.unsqueeze(1).expand_as(prefix)
            psign = torch.gather(psign, -1, older) * carry_s.unsqueeze(1).expand_as(psign)
            prefix = torch.gather(prefix, -1, older)
        carry, carry_s = prefix[:, -1], psign[:, -1]
        out.append(act_signed(prefix, psign, P, s0))
    return torch.cat(out, dim=1)


def prototypes(states, labels):
    y = labels.reshape(-1)
    s = states.reshape(-1, states.shape[-1])
    classes, inv = torch.unique(y, return_inverse=True)
    sums = torch.zeros(len(classes), s.shape[1], dtype=s.dtype).index_add_(0, inv, s)
    return classes, sums / torch.bincount(inv, minlength=len(classes)).to(s.dtype).unsqueeze(1)


def readout(states, classes, protos, block=None):
    s = states.reshape(-1, states.shape[-1])
    block = block or max(1024, (1 << 25) // len(protos))
    pred = torch.cat([classes[torch.cdist(s[i:i + block], protos).argmin(-1)] for i in range(0, len(s), block)])
    return pred.reshape(states.shape[:2])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=pathlib.Path, required=True)
    ap.add_argument("--certificate", type=pathlib.Path, required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--prototype-examples", type=int, default=1024)
    ap.add_argument("--lengths", default="128:64,8192:32,131072:8,1048576:2")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args()
    from regenerative_eval import load_model, make_problem, task_order, task_vocab
    from restoration_eval import transport_fields
    t0 = time.monotonic()
    cert = json.loads(a.certificate.read_text())
    if not cert.get("certified"):
        raise SystemExit("not certified")
    model = load_model(a.checkpoint, "", a.task, "cpu")
    f = transport_fields(model)[0]
    if getattr(f, "context_kernel", 0):
        raise SystemExit("token-only transports only")
    V = torch.tensor(cert["subspace"], dtype=torch.float64)
    P = torch.tensor(cert["frame"], dtype=torch.float64)
    perms = torch.tensor(cert["token_permutations"], dtype=torch.long)
    signs = torch.tensor(cert["token_signs"], dtype=torch.float64)
    start = f.start.detach().double()
    s0 = V.T @ (start / start.norm())
    vocab = task_vocab(a.task)
    tr = make_problem(a.task, vocab, a.prototype_examples, 128, a.seed)
    classes, protos = prototypes(exact_states(tr.inputs, perms, signs, P, s0), tr.labels)
    gaps = torch.cdist(protos, protos) + torch.eye(len(protos), dtype=protos.dtype) * 1e9
    report = {"checkpoint": a.checkpoint.name, "task": a.task, "seed": a.seed, "group_order": task_order(a.task),
              "labels_seen": len(classes), "smallest_prototype_gap": float(gaps.min()), "lengths": {}}
    print(f"  {len(classes)} labels, smallest prototype gap {report['smallest_prototype_gap']:.4f}", flush=True)
    for spec in a.lengths.split(","):
        L, n = (int(v) for v in spec.split(":"))
        pr = make_problem(a.task, vocab, n, L, a.seed + 555)
        hit = torch.zeros(L, dtype=torch.long)
        for i in range(n):
            pred = readout(exact_states(pr.inputs[i:i + 1], perms, signs, P, s0), classes, protos)
            hit += (pred == pr.labels[i:i + 1]).long().sum(0)
        report["lengths"][str(L)] = {"hits": int(hit.sum()), "positions": n * L, "accuracy": int(hit.sum()) / (n * L),
                                     "tail64": int(hit[-64:].sum()) / (n * min(64, L))}
        print(f"  L{L:<8d} transport readout last-64 {report['lengths'][str(L)]['tail64']:.4f} "
              f"(acc {report['lengths'][str(L)]['accuracy']:.4f})", flush=True)
    report["seconds_cpu"] = time.monotonic() - t0
    a.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
