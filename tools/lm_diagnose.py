"""Measure transport use and structure in a byte level WikiText 2 model."""
import argparse
import json
import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from lm_check import bits_per_byte, load  # noqa: E402
from zoology.config import ModelConfig  # noqa: E402
from zoology.mixers.tally_orbit import OrbitField, householder_pair  # noqa: E402
from zoology.model import LanguageModel  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=pathlib.Path, required=True)
    ap.add_argument("--data", type=pathlib.Path, required=True)
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args()
    ck = torch.load(a.checkpoint, map_location="cpu")
    model = LanguageModel(ModelConfig(**ck["config"]["model"])).cuda().eval()
    model.load_state_dict(ck["state_dict"])
    fields = [m for m in model.modules() if isinstance(m, OrbitField)]
    val = load(a.data, "validation")
    report = {"checkpoint": a.checkpoint.name, "layers": len(fields)}


    stats = {i: [] for i in range(len(fields))}
    hooks = []
    for i, f in enumerate(fields):
        def pre(mod, args, i=i):
            h = args[0]
            stats[i].append(h)
        hooks.append(f.register_forward_pre_hook(pre))
    x = torch.stack([val[s:s + a.window] for s in range(0, 64 * a.window, a.window)]).cuda()
    with torch.no_grad():
        model(x)
    for hk in hooks:
        hk.remove()
    contribution = []
    with torch.no_grad():
        for i, f in enumerate(fields):
            h = stats[i][0].float()
            state = f.last_state.float()
            r = f.read(f.state_norm(state).to(f.read.weight.dtype)).float()
            contribution.append({"read_over_hidden": float(r.norm(dim=-1).mean() / h.norm(dim=-1).mean()),
                                 "state_eigenvalues": [float(v) for v in torch.linalg.eigvalsh(
                                     (state.reshape(-1, state.shape[-1]).T @ state.reshape(-1, state.shape[-1]))
                                     / state.shape[0] / state.shape[1]).flip(0)]})
    report["contribution"] = contribution


    def off(layers):
        originals = {}
        for i in layers:
            f = fields[i]
            originals[i] = f.forward
            f.forward = (lambda hidden, *args, f=f, **kw: f.inner(hidden, *args, **kw))
        return originals

    def restore(originals):
        for i, fwd in originals.items():
            fields[i].forward = fwd

    with torch.no_grad():
        report["val_bpb"] = bits_per_byte(model, val, a.window, "cuda")
        o = off(range(len(fields)))
        report["val_bpb_transport_off"] = bits_per_byte(model, val, a.window, "cuda")
        restore(o)
        report["val_bpb_one_layer_off"] = []
        for i in range(len(fields)):
            o = off([i])
            report["val_bpb_one_layer_off"].append(bits_per_byte(model, val, a.window, "cuda"))
            restore(o)


    f0 = fields[0]
    with torch.no_grad():
        ids = torch.arange(256, device="cuda").unsqueeze(0)
        block = model.backbone.layers[0]
        z = f0.head_input(block.norm1(model.backbone.embeddings(ids)))
        u, v = f0.operator_head(z).float().chunk(2, dim=-1)
        ops = householder_pair(u, v, beta=f0.beta)[0].double().cpu()
    dist = (ops - torch.eye(ops.shape[-1], dtype=ops.dtype)).flatten(1).norm(dim=-1).numpy()
    counts = np.bincount(val.numpy(), minlength=256)
    seen = counts > 0
    freq = counts / counts.sum()
    report["layer0_operators"] = {
        "bytes_in_validation": int(seen.sum()),
        "distance_from_identity_quantiles": [float(q) for q in np.quantile(dist[seen], [0, .25, .5, .75, 1])],
        "frequency_weighted_distance": float((freq * dist).sum()),
        "near_identity_under_0.1": int((dist[seen] < .1).sum()),
        "most_frequent_bytes": [{"byte": int(b), "char": chr(int(b)) if 32 <= b < 127 else f"\\x{b:02x}",
                                 "frequency": float(freq[b]), "distance": float(dist[b])}
                                for b in np.argsort(-counts)[:12]],
    }
    a.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "contribution"}, indent=1))
    for i, c in enumerate(contribution):
        print(f"layer {i}: read/hidden {c['read_over_hidden']:.3f}  state eigenvalues "
              + " ".join(f"{e:.3f}" for e in c["state_eigenvalues"]))


if __name__ == "__main__":
    main()
