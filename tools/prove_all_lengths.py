"""Check every reachable transition and prototype output of a finite executor."""
import argparse
import hashlib
import json
import pathlib
import sys
import time

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from transport_readout import exact_states, prototypes  # noqa: E402


def validate_signed_maps(perms, signs):
    """Reject maps that cannot execute as signed permutations."""
    if perms.ndim != 2 or signs.shape != perms.shape or perms.shape[1] == 0:
        raise ValueError("invalid signed-map shape")
    expected = torch.arange(perms.shape[1]).expand_as(perms)
    if not torch.equal(perms.sort(dim=1).values, expected):
        raise ValueError("token maps must be permutations")
    if not bool(((signs == 1) | (signs == -1)).all()):
        raise ValueError("token signs must be -1 or +1")


def state_key(c):
    """Exact stored coordinates; rounding can merge distinct reachable states."""
    if not bool(torch.isfinite(c).all()):
        raise ValueError("non-finite state")
    return tuple(c.tolist())


def task_transitions(task):
    """(tokens x labels) next-label table, and the label of the empty prefix, for the tasks certified here."""
    import numpy as np
    from tools.product_task import SPECS as PRODUCTS, product_automaton
    from zoology.data.word_problems import (_compose, automaton_table, build_group, parse_automaton_task,
                                            parse_distractor_task, parse_reset_task)
    from zoology.data.word_problems import partial_table, parse_partial_task
    if parse_partial_task(task):
        return partial_table(task), 0
    if parse_automaton_task(task):
        return automaton_table(task), 0
    if task in PRODUCTS:
        T, s0 = product_automaton(task)[:2]
        return torch.as_tensor(np.asarray(T)), int(s0)
    parsed = parse_distractor_task(task)
    reset = parse_reset_task(task)
    group = parsed[0] if parsed else (reset or task)
    identity, gens, index = build_group(group)
    elems = sorted(index, key=index.get)
    table = [identity] + gens
    rows = [[index[_compose(g, e)] for e in elems] for g in table]
    if parsed:
        rows += [list(range(len(elems)))] * parsed[1]
    if reset:
        from zoology.data.word_problems import reset_spec
        rows += [[index[target]] * len(elems) for target in reset_spec(task)[2]]
    return torch.tensor(rows), index[identity]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=pathlib.Path, required=True)
    ap.add_argument("--certificate", type=pathlib.Path, required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--prototype-examples", type=int, default=1024)
    ap.add_argument("--prototype-names", choices=("labels", "own"), default="labels",
                    help="name each prototype by the task label, or by the model's own answer at length 128 (GPU)")
    ap.add_argument("--bare-arch", default="")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args()
    from regenerative_eval import load_model, make_problem, task_vocab
    from restoration_eval import transport_fields
    t0 = time.monotonic()
    cert = json.loads(a.certificate.read_text())
    report = {"checkpoint": a.checkpoint.name, "certificate": a.certificate.name, "task": a.task, "seed": a.seed}
    if not cert.get("certified") or "token_signs" not in cert:
        report.update(proved=False, reason="no axis certificate")
        a.out.write_text(json.dumps(report, indent=2) + "\n")
        return
    model = load_model(a.checkpoint, a.bare_arch, a.task, "cpu")
    f = transport_fields(model)[0]
    if getattr(f, "context_kernel", 0):
        raise ValueError("the proof requires token-only transitions")
    V = torch.tensor(cert["subspace"], dtype=torch.float64)
    P = torch.tensor(cert["frame"], dtype=torch.float64)
    perms = torch.tensor(cert["token_permutations"], dtype=torch.long)
    signs = torch.tensor(cert["token_signs"], dtype=torch.float64)
    validate_signed_maps(perms, signs)
    start = f.start.detach().double()
    s0 = V.T @ (start / start.norm())
    T, e = task_transitions(a.task)
    n_tok = perms.shape[0]
    n_sym = len(cert.get("alphabet", range(n_tok)))
    if T.shape[0] != n_tok:
        raise SystemExit(f"task has {T.shape[0]} tokens, certificate {n_tok}")


    tr = make_problem(a.task, task_vocab(a.task), a.prototype_examples, 128, a.seed)
    names = tr.labels
    if a.prototype_names == "own":
        from regenerative_eval import predict
        gpu = load_model(a.checkpoint, a.bare_arch, a.task, "cuda").eval()
        with torch.no_grad():
            names = torch.cat([predict(gpu, tr.inputs[i:i + 64].cuda()).cpu() for i in range(0, len(tr.inputs), 64)])
        report["prototype_names"] = "own"
        report["own_answers_differ_from_labels"] = int((names != tr.labels).sum())
        del gpu
    classes, protos = prototypes(exact_states(tr.inputs, perms, signs, P, s0), names)


    c0 = torch.linalg.pinv(P) @ s0
    def step(c, t):
        return torch.zeros_like(c).scatter_add_(0, perms[t], c * signs[t])
    key = state_key


    pair, states = {key(c0): e}, {key(c0): c0}
    frontier, bisim_ok, conflicts = [(c0, e)], True, 0
    while frontier:
        nxt = []
        for c, s in frontier:
            for t in cert.get("alphabet", range(n_tok)):
                c2, s2 = step(c, t), int(T[t, s])
                k = key(c2)
                if k in pair:
                    if pair[k] != s2:
                        bisim_ok, conflicts = False, conflicts + 1
                else:
                    pair[k], states[k] = s2, c2
                    nxt.append((c2, s2))
        frontier = nxt
        if len(pair) > 500_000:
            raise SystemExit("more than 500,000 reachable states")
    task_states = set(pair.values())
    one_to_one = len(task_states) == len(pair)


    keys = list(states)
    X = torch.stack([states[k] for k in keys]) @ P.T
    block = max(256, (1 << 25) // len(protos))
    k2 = min(2, len(protos))
    vals, idx = zip(*[torch.cdist(X[i:i + block], protos).topk(k2, largest=False) for i in range(0, len(X), block)])
    vals, idx = torch.cat(vals), torch.cat(idx)
    readout = classes[idx[:, 0]]
    wrong = int((readout != torch.tensor([pair[k] for k in keys])).sum())
    margin = float((vals[:, 1] - vals[:, 0]).min()) if k2 > 1 else float("inf")

    proved = bisim_ok and one_to_one and wrong == 0
    report.update(proved=proved, reachable_states=len(pair), task_states_reached=len(task_states), tokens=n_sym,
                  state_identity="exact stored float64 coordinates, without rounding",
                  transitions_checked=len(pair) * n_sym, bisimulation=bisim_ok, conflicts=conflicts,
                  one_to_one=one_to_one, readout_wrong_states=wrong, prototypes=len(classes),
                  smallest_readout_margin=margin, largest_distance_to_own_prototype=float(vals[:, 0].max()),
                  seconds_cpu=time.monotonic() - t0)
    if proved:
        indices = {k: i for i, k in enumerate(keys)}
        alphabet = list(cert.get("alphabet", range(n_tok)))
        table = [[indices[key(step(states[k], t))] for k in keys] for t in range(n_tok)]
        report.update(certified=True, token_table=table, start_state=indices[key(c0)],
                      readout=readout.tolist(), alphabet=alphabet,
                      checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
                      certificate_sha256=hashlib.sha256(a.certificate.read_bytes()).hexdigest())
    print(f"  {'PROVED' if proved else 'NOT PROVED'}: {len(pair):,} states x {n_sym} tokens = "
          f"{len(pair) * n_sym:,} transitions; bisimulation {bisim_ok}, one-to-one {one_to_one}, "
          f"readout wrong on {wrong} states, margin {margin:.4f}", flush=True)
    a.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
