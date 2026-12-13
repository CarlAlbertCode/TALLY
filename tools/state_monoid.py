"""Extract finite state maps from an affine transport and check task correctness."""
import argparse
import json
import pathlib
import sys
import time

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from permframe_certify import layer0_token_operators, token_count  # noqa: E402
from prove_all_lengths import task_transitions  # noqa: E402
from regenerative_eval import load_model, make_problem, task_order, task_vocab  # noqa: E402


def token_maps(model, n_tokens):
    """Each token's affine map (A, b) on the transport state, and the start state."""
    f, ops, start = layer0_token_operators(model, n_tokens)
    start = start / start.norm()
    if getattr(f, "reset_gate", False):
        block = model.backbone.layers[0]
        ids = torch.arange(n_tokens, device=model.backbone.embeddings.word_embeddings.weight.device).unsqueeze(0)
        with torch.no_grad():
            z = f.head_input(block.norm1(model.backbone.embeddings(ids)))
            gate = torch.sigmoid(f.gate_head(z).float())[0].double()
            if getattr(f, "reset_anchors", 0):
                anchors = f.anchors.double()
                anchors = anchors / anchors.norm(dim=-1, keepdim=True)
                target = torch.softmax(f.anchor_head(z).float()[0].double(), dim=-1) @ anchors
            else:
                target = start.expand(n_tokens, -1)
        return gate[:, 0], gate.unsqueeze(-1) * ops, (1 - gate) * target, start
    ones = torch.ones(n_tokens, dtype=ops.dtype)
    return ones, ops, torch.zeros(n_tokens, ops.shape[-1], dtype=ops.dtype), start


def cluster(states, radius, cap):
    """Leader clustering: centres are means of the points within `radius` of the first unclaimed point."""
    centres = []
    left = states
    while len(left) and len(centres) < cap:
        c = left[0]
        near = (left - c).norm(dim=-1) <= radius
        centres.append(left[near].mean(0))
        left = left[~near]
    return torch.stack(centres)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=pathlib.Path, required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--examples", type=int, default=256)
    ap.add_argument("--radius", type=float, default=0.25)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args()
    t0 = time.monotonic()
    model = load_model(a.checkpoint, "", a.task, "cpu")
    n_tokens, order = token_count(a.task), task_order(a.task)
    gate, A, b, start = token_maps(model, n_tokens)

    words = make_problem(a.task, task_vocab(a.task), a.examples, 128, a.seed)
    x = words.inputs
    state = start.expand(len(x), -1).clone()
    seen = []
    with torch.no_grad():
        for t in range(x.shape[1]):
            tok = x[:, t]
            state = (A[tok] @ state.unsqueeze(-1)).squeeze(-1) + b[tok]
            seen.append(state)
    states = torch.stack(seen, dim=1).reshape(-1, A.shape[-1])
    cap = max(512, 4 * order)
    centres = cluster(states, a.radius, cap)
    report = {"checkpoint": a.checkpoint.name, "task": a.task, "seed": a.seed, "group_order": order,
              "tokens": n_tokens, "radius": a.radius, "states": len(centres),
              "gate": [round(float(g), 4) for g in gate]}


    gaps = torch.cdist(centres, centres) + torch.eye(len(centres), dtype=centres.dtype) * 1e9
    margin = float(gaps.min())
    images = (A.unsqueeze(1) @ centres.unsqueeze(0).unsqueeze(-1)).squeeze(-1) + b.unsqueeze(1)
    d = torch.cdist(images.reshape(-1, centres.shape[-1]), centres)
    worst, nearest = d.min(dim=-1)
    epsilon = float(worst.max())
    table = nearest.reshape(n_tokens, len(centres))
    report.update(margin=margin, epsilon=epsilon, certified=bool(epsilon < margin / 2 and len(centres) < cap),
                  cluster_cap=cap,
                  constant_tokens=[int(t) for t in range(n_tokens) if len(set(table[t].tolist())) == 1],
                  permutation_tokens=[int(t) for t in range(n_tokens) if len(set(table[t].tolist())) == len(centres)])
    if not report["certified"]:
        report["reason"] = f"epsilon {epsilon:.4f} is not below margin/2 {margin / 2:.4f}"


    if report["certified"]:
        start_index = int(torch.cdist(start.reshape(1, -1), centres).argmin())
        labels = words.labels.reshape(-1)
        assign = torch.cat([torch.cdist(states[i:i + 4096], centres).argmin(dim=-1)
                            for i in range(0, len(states), 4096)])
        readout = {}
        for i in range(len(centres)):
            seen = labels[assign == i]
            readout[i] = int(seen.mode().values) if len(seen) else -1
        T, e = task_transitions(a.task)
        pair, frontier, ok, conflicts = {start_index: e}, [(start_index, e)], True, 0
        while frontier:
            nxt = []
            for i, s in frontier:
                for t in range(n_tokens):
                    j, s2 = int(table[t, i]), int(T[t, s])
                    if j in pair:
                        if pair[j] != s2:
                            ok, conflicts = False, conflicts + 1
                    else:
                        pair[j] = s2
                        nxt.append((j, s2))
            frontier = nxt
        one_to_one = len(set(pair.values())) == len(pair)
        wrong = [i for i, s in pair.items() if readout[i] != s]
        report.update(token_table=table.tolist(), readout=[readout[i] for i in range(len(centres))],
                      start_state=start_index, centres=centres.tolist(),
                      reachable_states=len(pair), task_states_reached=len(set(pair.values())), bisimulation=ok,
                      conflicts=conflicts, one_to_one=one_to_one, readout_wrong_states=len(wrong),
                      transitions_checked=len(pair) * n_tokens,
                      proved=bool(ok and one_to_one and not wrong and len(pair) == order))
    report["seconds_cpu"] = time.monotonic() - t0
    a.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "gate"}, indent=1), flush=True)
    print("  gate per token:", report["gate"], flush=True)


if __name__ == "__main__":
    main()
