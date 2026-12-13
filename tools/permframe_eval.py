"""Run a trained model with its layer-0 transport executed as exact permutations of a certified simplex frame."""
import argparse
import json
import pathlib
import sys
import time

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from permframe import act, act_signed, compose_prefix, compose_prefix_signed  # noqa: E402
from permframe_certify import layer0_token_operators, token_count  # noqa: E402
from regenerative_eval import load_model, make_problem, predict, segment_inner_mixers, set_segment, task_order, task_vocab  # noqa: E402
from restoration_eval import operators_and_start, transport_fields  # noqa: E402
from zoology.mixers.tally_orbit import prefix_operator_scan  # noqa: E402


def install(f, cert, token_actions, chunk):
    dev = next(f.parameters()).device
    V = torch.tensor(cert["subspace"], dtype=torch.float64, device=dev)
    P = torch.tensor(cert["frame"], dtype=torch.float64, device=dev)
    perms = torch.tensor(cert["token_permutations"], dtype=torch.long, device=dev)
    signs = (torch.tensor(cert["token_signs"], dtype=torch.float64, device=dev) if "token_signs" in cert else None)
    A = token_actions.to(dev).reshape(len(token_actions), -1)

    def forward(hidden, *args, **kwargs):
        ops, start = operators_and_start(f, hidden)
        if f.mode == "perm":
            B, L = ops.shape[:2]
            acts = (V.T @ ops.double() @ V).reshape(B, L, -1)
            s0 = V.T @ start.double()
            states, carry = [], None
            carry_sign = None
            for lo in range(0, L, chunk):
                a = acts[:, lo:lo + chunk]
                idx = torch.cdist(a.reshape(-1, a.shape[-1]), A).argmin(-1).reshape(a.shape[:2])
                if signs is None:
                    prefix = compose_prefix(perms[idx])
                    if carry is not None:
                        prefix = torch.gather(prefix, -1, carry.unsqueeze(1).expand_as(prefix))
                    carry = prefix[:, -1]
                    states.append((act(prefix, P, s0) @ V.T).float())
                else:
                    prefix, psign = compose_prefix_signed(perms[idx], signs[idx])
                    if carry is not None:
                        older = carry.unsqueeze(1).expand_as(prefix)
                        psign = torch.gather(psign, -1, older) * carry_sign.unsqueeze(1).expand_as(psign)
                        prefix = torch.gather(prefix, -1, older)
                    carry, carry_sign = prefix[:, -1], psign[:, -1]
                    states.append((act_signed(prefix, psign, P, s0) @ V.T).float())
            state = torch.cat(states, dim=1)
        else:
            state = prefix_operator_scan(ops) @ start
        shaped = hidden + f.read(f.state_norm(state).to(hidden.dtype))
        return f.inner(shaped, *args, **kwargs)
    f.forward = forward
    f.mode = "plain"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=pathlib.Path, required=True)
    ap.add_argument("--certificate", type=pathlib.Path, required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--bare-arch", default="")
    ap.add_argument("--lengths", default="128:64,8192:64,131072:16,1048576:4")
    ap.add_argument("--modes", default="perm,plain")
    ap.add_argument("--plain-max-length", type=int, default=131072)
    ap.add_argument("--inner-segment", type=int, default=131072)
    ap.add_argument("--chunk", type=int, default=1 << 16)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args()
    cert = json.loads(a.certificate.read_text())
    if not cert.get("certified"):
        raise SystemExit(f"{a.certificate.name}: not certified ({cert.get('reason') or cert.get('certificate')}); nothing to run")
    torch.manual_seed(0)
    dev = "cuda"
    model = load_model(a.checkpoint, a.bare_arch, a.task, dev)
    f = transport_fields(model)[0]
    with torch.no_grad():
        f0, ops, _ = layer0_token_operators(model, token_count(a.task))
        if getattr(f0, "context_kernel", 0):
            raise SystemExit("context-conditioned transport: its maps are per window, not per token; run frame execution "
                             "through tools/exact_finetune.py (the 'installed' evaluation)")
        ops = ops.to(dev)
    V = torch.tensor(cert["subspace"], dtype=torch.float64, device=dev)
    token_actions = V.T @ ops.to(dev) @ V
    install(f, cert, token_actions, a.chunk)
    segment_inner_mixers(model, a.inner_segment)
    order = task_order(a.task)
    vocab = task_vocab(a.task)
    report = {"checkpoint": a.checkpoint.name, "certificate": a.certificate.name, "task": a.task, "seed": a.seed,
              "inner_segment": a.inner_segment, "lengths": {}}
    for spec in a.lengths.split(","):
        L, nseq = (int(v) for v in spec.split(":"))
        pr = make_problem(a.task, vocab, nseq, L, a.seed + 555)
        row = {}
        for mode in [m for m in a.modes.split(",") if m != "plain" or L <= a.plain_max_length]:
            f.mode = mode
            hit = torch.zeros(L, dtype=torch.long)
            t0 = time.monotonic()
            with torch.no_grad():
                for i in range(nseq):
                    hit += (predict(model, pr.inputs[i:i + 1].to(dev)).cpu() == pr.labels[i:i + 1]).long().sum(0)
            row[mode] = {"hits": int(hit.sum()), "positions": nseq * L, "tail64_hits": int(hit[-64:].sum()),
                         "tail64_positions": nseq * min(64, L), "accuracy": int(hit.sum()) / (nseq * L),
                         "tail64": int(hit[-64:].sum()) / (nseq * min(64, L)), "seconds": time.monotonic() - t0}
        report["lengths"][str(L)] = row
        print(f"  L{L:<8d} " + "   ".join(f"{m} last-64 {v['tail64']:.4f} (acc {v['accuracy']:.4f})" for m, v in row.items()),
              flush=True)
    a.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
