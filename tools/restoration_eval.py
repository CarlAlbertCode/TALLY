"""Restoration: snap every transport state back onto its learned class centres every `period` tokens."""
import argparse
import json
import pathlib
import sys
import time

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from zoology.config import ModelConfig
from zoology.data.word_problems import build_group, build_word_problem
from zoology.mixers.tally_orbit import OrbitField, householder_pair, prefix_operator_scan

try:
    from zoology.mixers.tally_consistent import ConsistentOrbitField
    from zoology.mixers.tally_crystal import CrystalMixField, CrystalOrbitField
except ImportError:
    class _Absent:
        pass
    ConsistentOrbitField = CrystalMixField = CrystalOrbitField = _Absent
from zoology.model import LanguageModel


def transport_fields(model):
    return [m for m in model.modules()
            if isinstance(m, (OrbitField, CrystalOrbitField, ConsistentOrbitField, CrystalMixField))
            and getattr(m, "active", True)]


def operators_and_start(f, hidden):
    """The field's own operators and normalised start, exactly as its forward computes them."""
    if isinstance(f, (CrystalOrbitField, CrystalMixField)):
        return f.operators(hidden), f.start
    raw = f.operator_head(f.head_input(hidden) if hasattr(f, "head_input") else f.input_norm(hidden)).float()
    if isinstance(f, ConsistentOrbitField):
        u, v = raw.chunk(2, dim=-1)
        ops = householder_pair(u, v, beta=2.0)
    elif f.operator == "dense":
        ops = raw.reshape(*raw.shape[:-1], f.dim, f.dim) / (f.dim ** 0.5)
    else:
        if f.operator != "householder2":
            raise ValueError(f"restoration implemented for householder2 and dense orbit fields, not {f.operator}")
        u, v = raw.chunk(2, dim=-1)
        ops = householder_pair(u, v, beta=f.beta)
    start = f.start.float() / f.start.float().norm().clamp_min(1e-6)
    return ops, start


def install(f, period):
    """Replace the field's forward with a restored one; `f.centres` must be set before use."""
    def forward(hidden, *args, **kwargs):
        ops, start = operators_and_start(f, hidden)
        B, L = ops.shape[:2]
        states, cur = [], start.expand(B, -1)
        for lo in range(0, L, period):
            prefix = prefix_operator_scan(ops[:, lo:lo + period])
            chunk = (prefix @ cur.unsqueeze(-1)).squeeze(-1)
            states.append(chunk)
            if f.restore:
                d = torch.cdist(chunk[:, -1], f.centres)
                cur = f.centres[d.argmin(-1)]
            else:
                cur = chunk[:, -1]
        state = torch.cat(states, dim=1)
        f.last_state = state.detach()
        shaped = hidden + f.read(f.state_norm(state).to(hidden.dtype))
        return f.inner(shaped, *args, **kwargs)
    f.forward = forward
    f.restore = False


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=pathlib.Path, required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--period", type=int, default=64)
    ap.add_argument("--codebook-examples", type=int, default=2000)
    ap.add_argument("--lengths", default="128:64,2048:64,8192:64,32768:16,131072:16,1048576:4")
    ap.add_argument("--inner-segment", type=int, default=0,
                    help="feed the inner fla layers this many tokens at a time with carried state (0 = off)")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args()
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.checkpoint, map_location="cpu")
    model = LanguageModel(ModelConfig(**ck["config"]["model"]))
    model.load_state_dict(ck["state_dict"])
    model = model.to(dev).eval()
    fields = transport_fields(model)
    order = len(build_group(a.task)[2])
    vocab = 1 << (max(order, 16) - 1).bit_length()


    tr = build_word_problem(group=a.task, vocab_size=vocab, num_examples=a.codebook_examples,
                            input_seq_len=128, seed=a.seed)
    sums = [torch.zeros(order, f.dim, device=dev, dtype=torch.float64) for f in fields]
    counts = torch.zeros(order, device=dev, dtype=torch.float64)
    with torch.no_grad():
        for i in range(0, a.codebook_examples, 64):
            x, y = tr.inputs[i:i + 64].to(dev), tr.labels[i:i + 64].to(dev)
            model(x)
            yy = y.reshape(-1)
            counts.index_add_(0, yy, torch.ones_like(yy, dtype=torch.float64))
            for k, f in enumerate(fields):
                sums[k].index_add_(0, yy, f.last_state.reshape(-1, f.dim).double())
    seen = counts > 0
    for k, f in enumerate(fields):
        f.centres = (sums[k][seen] / counts[seen].unsqueeze(-1)).float()
        install(f, a.period)
    if a.inner_segment:
        from regenerative_eval import segment_inner_mixers
        segment_inner_mixers(model, a.inner_segment)
    centre_dist = [torch.cdist(f.centres, f.centres) + 1e9 * torch.eye(len(f.centres), device=dev) for f in fields]
    report = {"checkpoint": str(a.checkpoint.name), "task": a.task, "seed": a.seed, "period": a.period, "inner_segment": a.inner_segment,
              "transport_layers": len(fields), "classes_in_codebook": int(seen.sum()),
              "margins_half_min_centre_distance": [float(d.min() / 2) for d in centre_dist], "lengths": {}}

    for spec in a.lengths.split(","):
        L, nseq = (int(v) for v in spec.split(":"))
        pr = build_word_problem(group=a.task, vocab_size=vocab, num_examples=nseq, input_seq_len=L, seed=a.seed + 555)
        row = {}
        for mode in ("restored", "unrestored"):
            for f in fields:
                f.restore = mode == "restored"
            hit = torch.zeros(L, dtype=torch.long)
            t0 = time.monotonic()
            with torch.no_grad():
                for i in range(nseq):
                    hit += (model(pr.inputs[i:i + 1].to(dev)).argmax(-1).cpu() == pr.labels[i:i + 1]).long().sum(0)
            row[mode] = {"hits": int(hit.sum()), "positions": nseq * L, "tail64_hits": int(hit[-64:].sum()),
                         "tail64_positions": nseq * min(64, L), "accuracy": int(hit.sum()) / (nseq * L),
                         "tail64": int(hit[-64:].sum()) / (nseq * min(64, L)), "seconds": time.monotonic() - t0}
        report["lengths"][str(L)] = row
        print(f"  L{L:<8d} restored last-64 {row['restored']['tail64']:.4f} (acc {row['restored']['accuracy']:.4f})   "
              f"unrestored {row['unrestored']['tail64']:.4f} (acc {row['unrestored']['accuracy']:.4f})", flush=True)
    a.out.write_text(json.dumps(report, indent=2) + "\n")
    print("margins:", [round(m, 4) for m in report["margins_half_min_centre_distance"]], " classes:", report["classes_in_codebook"])


if __name__ == "__main__":
    main()
