"""Extract a codebook and evaluate snapped transport execution."""
import argparse
import json
import pathlib
import sys
import time

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from restoration_eval import operators_and_start, transport_fields  # noqa: E402
from zoology.config import ModelConfig  # noqa: E402
from zoology.data.word_problems import build_group, build_word_problem  # noqa: E402
from zoology.mixers.tally_orbit import prefix_operator_scan  # noqa: E402
from zoology.model import LanguageModel  # noqa: E402


def task_order(task):
    from tools.product_task import SPECS as PRODUCTS, product_automaton
    from zoology.data.word_problems import (parse_automaton_task, parse_distractor_task, parse_modifier_task,
                                            parse_reset_task)
    from zoology.data.word_problems import parse_partial_task
    if parse_partial_task(task):
        return 2 * parse_partial_task(task)
    if parse_automaton_task(task):
        return parse_automaton_task(task)
    if task in PRODUCTS:
        return product_automaton(task)[2]["order"]
    if parse_reset_task(task):
        return len(build_group(parse_reset_task(task))[2])
    if parse_modifier_task(task):
        return len(build_group(parse_modifier_task(task))[2])
    parsed = parse_distractor_task(task)
    return len(build_group(parsed[0] if parsed else task)[2])


def task_vocab(task):
    """Output/input vocabulary: a power of two holding every label AND every input token."""
    from tools.product_task import SPECS as PRODUCTS, product_automaton
    from zoology.data.word_problems import (distractor_tokens, modifier_tokens, parse_distractor_task,
                                            parse_modifier_task, parse_reset_task, reset_tokens)
    from zoology.data.word_problems import automaton_table, parse_automaton_task
    from zoology.data.word_problems import partial_table, parse_partial_task
    tokens = (partial_table(task).shape[0] if parse_partial_task(task)
              else automaton_table(task).shape[0] if parse_automaton_task(task)
              else product_automaton(task)[2]["tokens"] if task in PRODUCTS
              else reset_tokens(task) if parse_reset_task(task)
              else distractor_tokens(task) if parse_distractor_task(task)
              else modifier_tokens(task) if parse_modifier_task(task) else len(build_group(task)[1]) + 1)
    return 1 << (max(task_order(task), tokens, 16) - 1).bit_length()


def make_problem(task, vocab, n, L, seed):
    """Build a word-problem, product, distractor or modifier task."""
    from tools.product_task import SPECS as PRODUCTS, build_product_problem
    from zoology.data.word_problems import (build_distractor_problem, build_modifier_problem, build_reset_problem,
                                            parse_distractor_task, parse_modifier_task, parse_reset_task)
    from zoology.data.word_problems import build_automaton_problem, parse_automaton_task
    from zoology.data.word_problems import parse_partial_task
    if parse_automaton_task(task) or parse_partial_task(task):
        return build_automaton_problem(task=task, vocab_size=vocab, num_examples=n, input_seq_len=L, seed=seed)
    if parse_reset_task(task):
        return build_reset_problem(task=task, vocab_size=vocab, num_examples=n, input_seq_len=L, seed=seed)
    if parse_modifier_task(task):
        return build_modifier_problem(task=task, vocab_size=vocab, num_examples=n, input_seq_len=L, seed=seed)
    if parse_distractor_task(task):
        return build_distractor_problem(task=task, vocab_size=vocab, num_examples=n, input_seq_len=L, seed=seed)
    if task in PRODUCTS:
        return build_product_problem(spec=task, vocab_size=vocab, num_examples=n, input_seq_len=L, seed=seed)
    return build_word_problem(group=task, vocab_size=vocab, num_examples=n, input_seq_len=L, seed=seed)


def load_model(path, arch, task, dev):
    """A checkpoint with its config, or (with `arch`) a bare state dict of the iclr-protocol model."""
    ck = torch.load(path, map_location="cpu")
    if arch:
        from zoology.experiments import iclr_protocol as P
        from zoology.experiments.architectures import ARCHITECTURES
        order = task_order(task)
        vocab = task_vocab(task)
        model = LanguageModel(ModelConfig(block_type="TransformerBlock", vocab_size=vocab, d_model=P.D_MODEL,
                                          n_layers=P.N_LAYERS, sequence_mixer=ARCHITECTURES[arch](P.D_MODEL),
                                          max_position_embeddings=0, name=arch))
        model.load_state_dict(ck, strict=True)
    else:
        model = LanguageModel(ModelConfig(**ck["config"]["model"]))
        model.load_state_dict(ck["state_dict"])
    return model.to(dev).eval()


def nearest(flat: torch.Tensor, codebook_flat: torch.Tensor, block: int = 1 << 15) -> torch.Tensor:
    """Index of the nearest codebook row for every row of `flat` (squared Euclidean), in blocks."""
    half_sq = 0.5 * (codebook_flat ** 2).sum(-1)
    step = max(1, block * 64 // max(1, codebook_flat.shape[0]))
    out = torch.empty(flat.shape[0], dtype=torch.long, device=flat.device)
    for lo in range(0, flat.shape[0], step):
        out[lo:lo + step] = (flat[lo:lo + step] @ codebook_flat.T - half_sq).argmax(-1)
    return out


def snap(M: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
    r = M.shape[-1]
    idx = nearest(M.reshape(-1, r * r), codebook.reshape(-1, r * r))
    return codebook[idx].reshape(M.shape)


def regenerative_prefix(A: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
    B, L, r, _ = A.shape
    P = snap(A, codebook)
    shift = 1
    while shift < L:
        eye = torch.eye(r, device=A.device, dtype=A.dtype).expand(B, shift, r, r)
        P = snap(P @ torch.cat([eye, P[:, :-shift]], dim=1), codebook)
        shift *= 2
    return P


def leader_cluster(points: torch.Tensor, tau: float, cap: int) -> torch.Tensor | None:
    """Greedy radius clustering in point order; centres are member means."""
    remaining = torch.ones(points.shape[0], dtype=torch.bool, device=points.device)
    centres = []
    while remaining.any():
        if len(centres) >= cap:
            return None
        i = int(remaining.nonzero()[0])
        members = remaining & ((points - points[i]).norm(dim=-1) < tau)
        centres.append(points[members].mean(0))
        remaining &= ~members
    return torch.stack(centres)


def orthogonalise(M: torch.Tensor) -> torch.Tensor:
    U, _, Vh = torch.linalg.svd(M.double())
    return (U @ Vh).float()


def predict(model, x, block=1 << 16):
    """argmax of the logits, applying the output head a block of positions at a time (A7 at 1M tokens)."""
    block = min(block, max(1024, (1 << 28) // max(1, model.lm_head.out_features)))
    hidden = model(x, return_embeddings=True)
    return torch.cat([model.lm_head(hidden[:, lo:lo + block]).argmax(-1) for lo in range(0, hidden.shape[1], block)], 1)


class _SegmentCache:
    """Carries one fla layer's recurrent and conv states from one segment to the next."""

    def __init__(self):
        self.state = None

    def __len__(self):
        return 1 << 30

    def __getitem__(self, _idx):
        return self.state

    def update(self, recurrent_state=None, conv_state=None, **_kwargs):
        self.state = {"recurrent_state": recurrent_state, "conv_state": conv_state}


def segment_inner_mixers(model, segment):
    """Feed every fla GatedDeltaProduct adapter `segment` tokens at a time with carried state (0 = off)."""
    from zoology.mixers.delta_upgrades import GatedDeltaProduct
    for m in model.modules():
        if not isinstance(m, GatedDeltaProduct):
            continue
        if m.learn_init_state or m.init_state_mode != "zero":
            raise ValueError("segmented evaluation implemented for zero-start DeltaProduct only")
        if getattr(m.inner, "layer_idx", None) is None:
            m.inner.layer_idx = 0
        full = m.forward.__func__.__get__(m) if hasattr(m.forward, "__func__") else m.forward

        def forward(hidden_states, _m=m, _full=full, **kwargs):
            if _m.segment <= 0 or hidden_states.shape[1] <= _m.segment:
                return _full(hidden_states, **kwargs)
            cache, outs = _SegmentCache(), []
            with torch.autocast(device_type=hidden_states.device.type, dtype=torch.bfloat16,
                                enabled=hidden_states.is_cuda):
                for lo in range(0, hidden_states.shape[1], _m.segment):
                    o, _, _ = _m.inner(hidden_states[:, lo:lo + _m.segment], past_key_values=cache, use_cache=True)
                    outs.append(o)
            return torch.cat(outs, dim=1).to(hidden_states.dtype)
        m.forward = forward
        m.segment = segment


def set_segment(model, segment):
    for m in model.modules():
        if hasattr(m, "segment"):
            m.segment = segment


def install(f, chunk):
    def forward(hidden, *args, **kwargs):
        ops, start = operators_and_start(f, hidden)
        if f.mode == "project" and f.regenerate:

            V = f.subspace
            state = ((prefix_operator_scan(V.T @ ops @ V) @ (V.T @ start)) @ V.T)
        elif f.mode == "regen" and f.regenerate:
            V = f.subspace
            A = V.T @ ops @ V
            B, L = ops.shape[:2]
            s0 = V.T @ start
            states, carry = [], None
            for lo in range(0, L, chunk):
                P = regenerative_prefix(A[:, lo:lo + chunk], f.codebook)
                if carry is not None:
                    P = snap(P @ carry.unsqueeze(1), f.codebook)
                carry = P[:, -1]
                states.append((P @ s0) @ V.T)
            state = torch.cat(states, dim=1)
        else:
            prefix = prefix_operator_scan(ops)
            state = prefix @ start
            if f.mode == "collect":
                f.collected.append(prefix.reshape(-1, f.dim, f.dim))
                f.collected_states.append(state.reshape(-1, f.dim))
        f.last_state = state.detach()
        shaped = hidden + f.read(f.state_norm(state).to(hidden.dtype))
        return f.inner(shaped, *args, **kwargs)
    f.forward = forward
    f.mode, f.regenerate, f.collected, f.collected_states = "plain", False, [], []


def build_codebook(f, labels, order, tau, rank_floor, cap):
    """Label-free codebook for one field; labels are used only for the returned diagnostic."""
    P, S = torch.cat(f.collected).float(), torch.cat(f.collected_states).float()
    f.collected, f.collected_states = [], []
    moment = S.double().T @ S.double() / len(S)
    if not (torch.isfinite(P).all() and torch.isfinite(S).all() and torch.isfinite(moment).all()):
        f.regenerate = False
        return {"non_finite_transport": True, "codebook_size": None, "regenerated": False}
    try:
        ev, vecs = torch.linalg.eigh(moment)
    except torch.linalg.LinAlgError:
        f.regenerate = False
        return {"ill_conditioned_transport": True, "codebook_size": None, "regenerated": False}
    ev, vecs = ev.float(), vecs.float()
    keep = ev >= rank_floor * ev.max()
    V = vecs[:, keep]
    r = V.shape[1]
    acts = (V.T @ P @ V).reshape(len(P), r * r)
    row = {"state_eigenvalues": [round(float(e), 6) for e in ev.flip(0)], "subspace_rank": r,
           "invariance_leak_max": float((P @ V - V @ (V.T @ P @ V)).norm(dim=(-2, -1)).max())}
    centres = leader_cluster(acts, tau, cap)
    if centres is None:
        row.update(codebook_size=f">{cap}", regenerated=False)
        f.regenerate = False
        return row
    C = orthogonalise(centres.reshape(-1, r, r))
    flat = C.reshape(-1, r * r)
    dist = torch.cdist(flat, flat) + 1e9 * torch.eye(len(flat), device=flat.device)
    margin = float(dist.min()) / 2 if len(flat) > 1 else float("inf")
    closure = 0.0
    for i in range(len(C)):
        prods = (C[i] @ C).reshape(-1, r * r)
        closure = max(closure, float((prods - flat[nearest(prods, flat)]).norm(dim=-1).max()))
    assign = nearest(acts, flat)
    member = float((acts - flat[assign]).norm(dim=-1).max())
    f.subspace, f.codebook = V, C
    f.regenerate = closure < margin / 2 and member < margin
    character_norm = float((torch.diagonal(C, dim1=-2, dim2=-1).sum(-1) ** 2).mean())
    row.update(codebook_size=len(C), margin_half_min_distance=margin, closure_residual=closure,
               member_residual=member, regenerated=bool(f.regenerate), diagnostic_character_norm=character_norm)
    if labels is not None:
        shared = torch.unique(assign * order + labels)
        row.update(diagnostic_codebook_label_pairs=int(shared.numel()),
                   diagnostic_labels_seen=int(torch.unique(labels).numel()))
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=pathlib.Path, required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--rank-floor", type=float, default=0.05)
    ap.add_argument("--max-codebook", type=int, default=8192)
    ap.add_argument("--codebook-examples", type=int, default=1024)
    ap.add_argument("--codebook-seed", type=int, default=None, help="data seed for the codebook words (default: --seed)")
    ap.add_argument("--chunk", type=int, default=1 << 16)
    ap.add_argument("--lengths", default="128:64,2048:64,8192:64,32768:16,131072:16,1048576:4")
    ap.add_argument("--modes", default="regen,plain,project")
    ap.add_argument("--inner-segment", type=int, default=0)
    ap.add_argument("--check-segments", default="", help="L:n -- compare segmented and unsegmented predictions first")
    ap.add_argument("--plain-max-length", type=int, default=131072, help="plain mode is skipped above this length")
    ap.add_argument("--bare-arch", default="", help="architecture name for a bare state-dict checkpoint")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args()
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(a.checkpoint, a.bare_arch, a.task, dev)
    fields = transport_fields(model)
    order = task_order(a.task)
    vocab = task_vocab(a.task)
    for f in fields:
        install(f, a.chunk)

    codebook_seed = a.seed if a.codebook_seed is None else a.codebook_seed
    tr = make_problem(a.task, vocab, a.codebook_examples, 128, codebook_seed)
    for f in fields:
        f.mode = "collect"
    with torch.no_grad():
        for i in range(0, a.codebook_examples, 64):
            model(tr.inputs[i:i + 64].to(dev))
    for f in fields:
        f.mode = "plain"
    report = {"checkpoint": a.checkpoint.name, "modes": a.modes, "plain_max_length": a.plain_max_length, "task": a.task, "group_order": order, "seed": a.seed, "tau": a.tau,
              "rank_floor": a.rank_floor, "max_codebook": a.max_codebook, "codebook_examples": a.codebook_examples, "codebook_seed": codebook_seed,
              "chunk": a.chunk, "fields": [], "lengths": {}}
    labels = tr.labels.reshape(-1).to(dev)
    for k, f in enumerate(fields):
        row = build_codebook(f, labels, order, a.tau, a.rank_floor, a.max_codebook)
        report["fields"].append(row)
        print(f"  field {k}: " + "  ".join(f"{key}={val}" for key, val in row.items() if key != "state_eigenvalues"), flush=True)

    segment_inner_mixers(model, 0)
    if a.check_segments:
        L, nseq = (int(v) for v in a.check_segments.split(":"))
        pr = make_problem(a.task, vocab, nseq, L, a.seed + 777)
        check = {}
        for mode in [m for m in a.modes.split(",")]:
            for f in fields:
                f.mode = mode
            differ = hits_full = hits_seg = 0
            with torch.no_grad():
                for i in range(nseq):
                    x = pr.inputs[i:i + 1].to(dev)
                    set_segment(model, 0)
                    full = predict(model, x).cpu()
                    set_segment(model, a.inner_segment)
                    seg = predict(model, x).cpu()
                    differ += int((full != seg).sum())
                    hits_full += int((full == pr.labels[i:i + 1]).sum())
                    hits_seg += int((seg == pr.labels[i:i + 1]).sum())
            check[mode] = {"positions": L * nseq, "differing_predictions": differ,
                           "hits_unsegmented": hits_full, "hits_segmented": hits_seg}
            print(f"  segment check L{L} x{nseq} {mode}: {differ} differing predictions "
                  f"(hits {hits_full} unsegmented, {hits_seg} segmented)", flush=True)
        report["segment_check"] = {"length": L, "sequences": nseq, "segment": a.inner_segment, "modes": check}
    set_segment(model, a.inner_segment)
    report["inner_segment"] = a.inner_segment

    for spec in a.lengths.split(","):
        L, nseq = (int(v) for v in spec.split(":"))
        pr = make_problem(a.task, vocab, nseq, L, a.seed + 555)
        row = {}
        for mode in [m for m in a.modes.split(",") if m != "plain" or L <= a.plain_max_length]:
            for f in fields:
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
