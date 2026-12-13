"""Extract and check a layer-0 frame certificate on CPU."""
import argparse
import itertools
import json
import pathlib
import sys
import time

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from permframe import axis_maps, certified_state_count, find_axis_frame, find_frame, token_permutations  # noqa: E402
from regenerative_eval import load_model, make_problem, task_order, task_vocab  # noqa: E402
from restoration_eval import operators_and_start, transport_fields  # noqa: E402
from zoology.mixers.tally_orbit import prefix_operator_scan  # noqa: E402


def token_count(task):
    from tools.product_task import SPECS as PRODUCTS, product_automaton
    from zoology.data.word_problems import (build_group, distractor_tokens, modifier_tokens, parse_distractor_task,
                                            parse_modifier_task, parse_reset_task, reset_tokens)
    from zoology.data.word_problems import automaton_table, parse_automaton_task
    from zoology.data.word_problems import partial_table, parse_partial_task
    if parse_partial_task(task):
        return partial_table(task).shape[0]
    if parse_automaton_task(task):
        return automaton_table(task).shape[0]
    if parse_reset_task(task):
        return reset_tokens(task)
    if parse_distractor_task(task):
        return distractor_tokens(task)
    if parse_modifier_task(task):
        return modifier_tokens(task)
    return product_automaton(task)[2]["tokens"] if task in PRODUCTS else len(build_group(task)[1]) + 1


def layer0_operators(model, n_tokens):
    """Layer 0's operators per token, or per context window when the transport reads context."""
    f = transport_fields(model)[0]
    k = int(getattr(f, "context_kernel", 0))
    if k == 0:
        f, ops, start = layer0_token_operators(model, n_tokens)
        return f, ops, start, None
    block = model.backbone.layers[0]
    dev = model.backbone.embeddings.word_embeddings.weight.device
    windows, ops = [], []
    with torch.no_grad():
        for length in range(1, k + 1):
            ws = list(itertools.product(range(n_tokens), repeat=length))
            ids = torch.tensor(ws, device=dev)
            o, start = operators_and_start(f, block.norm1(model.backbone.embeddings(ids)))
            windows += ws
            ops.append(o[:, -1].double())
    return f, torch.cat(ops), start.double(), windows


def sequence_states(model, f, words, start):
    """Transport states on real sequences, computed by the layer itself (needed when operators depend on context)."""
    block = model.backbone.layers[0]
    dev = model.backbone.embeddings.word_embeddings.weight.device
    with torch.no_grad():
        o, _ = operators_and_start(f, block.norm1(model.backbone.embeddings(words.to(dev))))
    return (prefix_operator_scan(o.double()) @ start).reshape(-1, o.shape[-1])


def distinct(actions, tol=.05):
    """Representatives of distinct numerical actions used by the frame search."""
    reps = []
    for a in actions:
        if all(float((a - q).norm()) > tol for q in reps):
            reps.append(a)
    return torch.stack(reps)


def role_check(task, windows, perms, signs):
    """Count the windows whose certified map matches the modifier rule."""
    from zoology.data.word_problems import modifier_roles
    roles = modifier_roles(task)
    m = perms.shape[1]
    ident = (tuple(range(m)), (1.0,) * m)
    maps = {w: (tuple(p.tolist()), tuple(float(x) for x in s.tolist())) for w, p, s in zip(windows, perms, signs)}

    def inverse(mp):
        p, s = mp
        q, t = [0] * m, [1.0] * m
        for j in range(m):
            q[p[j]], t[p[j]] = j, s[j]
        return tuple(q), tuple(t)

    correct = 0
    for w, mp in maps.items():
        last, prev = w[-1], (w[-2] if len(w) > 1 else None)
        if last in roles["generators"]:
            plain = maps[(last,)]
            expected = ident if prev == roles["skip"] else inverse(plain) if prev == roles["inv"] else plain
        else:
            expected = ident
        correct += mp == expected
    return correct, len(maps)


def layer0_token_operators(model, n_tokens):
    block = model.backbone.layers[0]
    f = transport_fields(model)[0]
    ids = torch.arange(n_tokens, device=model.backbone.embeddings.word_embeddings.weight.device).unsqueeze(0)
    with torch.no_grad():
        hidden = block.norm1(model.backbone.embeddings(ids))
        ops, start = operators_and_start(f, hidden)
    return f, ops[0].double(), start.double()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=pathlib.Path, required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--bare-arch", default="")
    ap.add_argument("--rank-floor", type=float, default=0.05)
    ap.add_argument("--examples", type=int, default=256)
    ap.add_argument("--frame", choices=("simplex", "axis"), default="simplex",
                    help="simplex: vertices of a regular simplex (permutation representations); "
                         "axis: axes permuted up to sign (monomial representations, a superset)")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args()
    t0 = time.monotonic()
    model = load_model(a.checkpoint, a.bare_arch, a.task, "cpu")
    n_tokens = token_count(a.task)
    f, ops, start, windows = layer0_operators(model, n_tokens)
    order = task_order(a.task)
    vocab = task_vocab(a.task)
    words = make_problem(a.task, vocab, a.examples, 128, a.seed).inputs
    if windows is None:
        states = (prefix_operator_scan(ops[words]) @ start).reshape(-1, ops.shape[-1])
    else:
        states = sequence_states(model, f, words, start)
    moment = states.T @ states / len(states)
    if not (torch.isfinite(ops).all() and torch.isfinite(states).all() and torch.isfinite(moment).all()):
        a.out.write_text(json.dumps({"checkpoint": a.checkpoint.name, "task": a.task, "seed": a.seed,
                                     "certified": False, "reason": "non-finite transport"}, indent=2) + "\n")
        print("not certified: non-finite transport", flush=True)
        return
    try:
        ev, vecs = torch.linalg.eigh(moment)
    except torch.linalg.LinAlgError:
        a.out.write_text(json.dumps({"checkpoint": a.checkpoint.name, "task": a.task, "seed": a.seed,
                                     "certified": False, "reason": "ill-conditioned transport"}, indent=2) + "\n")
        print("not certified: ill-conditioned transport", flush=True)
        return
    V = vecs[:, ev >= a.rank_floor * ev.max()]
    r = V.shape[1]
    actions = V.T @ ops @ V
    report = {"checkpoint": a.checkpoint.name, "task": a.task, "seed": a.seed, "group_order": order, "tokens": n_tokens,
              "subspace_rank": r, "rank_floor": a.rank_floor, "examples": a.examples, "frame_kind": a.frame}
    from zoology.data.word_problems import task_alphabet
    alphabet = task_alphabet(a.task, n_tokens) if windows is None else list(range(n_tokens))
    if len(alphabet) < n_tokens:
        report.update(alphabet=alphabet, alphabet_size=len(alphabet))
    used = actions[alphabet]
    search = used
    if windows is not None:
        search = distinct(actions)
        report.update(context_kernel=int(f.context_kernel), windows=len(windows), distinct_window_actions=len(search))
    P, info = (find_axis_frame(search) if a.frame == "axis" else find_frame(search))
    report["frame_search"] = info
    if P is None:
        report.update(certified=False, reason=info.get("reason"))
    elif a.frame == "axis":
        maps, cert = axis_maps(used, P)
        report["certificate"] = cert
        report["certified"] = maps is not None
        if maps is not None:
            perms, signs = maps
            report["certified_states"] = certified_state_count(perms, signs)
            if len(alphabet) < n_tokens:
                full_p = torch.arange(P.shape[1]).repeat(n_tokens, 1)
                full_s = torch.ones(n_tokens, P.shape[1], dtype=signs.dtype)
                full_p[alphabet], full_s[alphabet] = perms, signs
                perms, signs = full_p, full_s
            report.update(frame=P.tolist(), subspace=V.tolist(), token_permutations=perms.tolist(),
                          token_signs=signs.tolist(),
                          no_op_is_identity=bool(torch.equal(perms[0], torch.arange(P.shape[1])) and bool((signs[0] > 0).all())))
            if windows is not None:
                report["window_list"] = [list(w) for w in windows]
                from zoology.data.word_problems import parse_modifier_task
                if parse_modifier_task(a.task):
                    report["role_windows_correct"] = list(role_check(a.task, windows, perms, signs))
    else:
        perms, cert = token_permutations(actions, P)
        report["certificate"] = cert
        report["certified"] = perms is not None
        if perms is not None:
            report["certified_states"] = certified_state_count(perms, None)
            report.update(frame=P.tolist(), subspace=V.tolist(), token_permutations=perms.tolist(),
                          no_op_is_identity=bool(torch.equal(perms[0], torch.arange(P.shape[1]))))
    report["seconds_cpu"] = time.monotonic() - t0
    a.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("frame", "subspace", "window_list")}), flush=True)


if __name__ == "__main__":
    main()
