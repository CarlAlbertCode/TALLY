"""Check that the learned codebook is isomorphic to the task group, and compare its character."""
import argparse
import json
import pathlib
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from regenerative_eval import build_codebook, install, nearest  # noqa: E402
from restoration_eval import transport_fields  # noqa: E402
from zoology.config import ModelConfig  # noqa: E402
from zoology.data.word_problems import _compose, build_group, build_word_problem  # noqa: E402
from zoology.model import LanguageModel  # noqa: E402


def sign(p):
    seen, s = set(), 1
    for i in range(len(p)):
        if i in seen:
            continue
        j, n = i, 0
        while j not in seen:
            seen.add(j)
            j = p[j]
            n += 1
        s *= -1 if n % 2 == 0 else 1
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=pathlib.Path, required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--rank-floor", type=float, default=0.05)
    ap.add_argument("--max-codebook", type=int, default=8192)
    ap.add_argument("--codebook-examples", type=int, default=1024)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args()
    torch.manual_seed(0)
    dev = "cuda"
    ck = torch.load(a.checkpoint, map_location="cpu")
    model = LanguageModel(ModelConfig(**ck["config"]["model"]))
    model.load_state_dict(ck["state_dict"])
    model = model.to(dev).eval()
    f = transport_fields(model)[0]
    install(f, 1 << 16)
    identity, _, index = build_group(a.task)
    perms = sorted(index, key=index.get)
    order = len(perms)
    vocab = 1 << (max(order, 16) - 1).bit_length()
    tr = build_word_problem(group=a.task, vocab_size=vocab, num_examples=a.codebook_examples, input_seq_len=128, seed=a.seed)
    f.mode = "collect"
    with torch.no_grad():
        for i in range(0, a.codebook_examples, 64):
            model(tr.inputs[i:i + 64].to(dev))
    f.mode = "plain"
    P = torch.cat(f.collected).float()
    labels = tr.labels.reshape(-1).to(dev)
    row = build_codebook(f, labels, order, a.tau, a.rank_floor, a.max_codebook)
    report = {"checkpoint": a.checkpoint.name, "task": a.task, "seed": a.seed, "group_order": order, "codebook": row}
    if not row.get("regenerated"):
        report["verdict"] = "layer-0 codebook not certified; no diagnostic"
    else:
        V, C = f.subspace, f.codebook
        K, r = C.shape[0], C.shape[1]
        flat = C.reshape(K, r * r)
        acts = (V.T @ P @ V).reshape(len(P), r * r)
        assign = nearest(acts, flat)
        counts = torch.zeros(K, order, device=dev).index_put_((assign, labels), torch.ones_like(labels, dtype=torch.float),
                                                               accumulate=True)
        lab = counts.argmax(-1)
        purity = float(counts.max(-1).values.sum() / counts.sum())
        bijection = int(torch.unique(lab).numel()) == order == K
        table = torch.stack([nearest((C[i] @ C).reshape(K, r * r), flat) for i in range(K)])
        lab_list, table_cpu = lab.tolist(), table.cpu()
        hom_left = hom_right = 0
        for i in range(K):
            for j in range(K):
                got = lab_list[int(table_cpu[i, j])]
                hom_left += got == index[_compose(perms[lab_list[i]], perms[lab_list[j]])]
                hom_right += got == index[_compose(perms[lab_list[j]], perms[lab_list[i]])]
        traces = torch.diagonal(C, dim1=-2, dim2=-1).sum(-1).cpu()
        fix = torch.tensor([sum(1 for k, v in enumerate(perms[l]) if k == v) - 1 for l in lab_list], dtype=torch.float)
        sgn = torch.tensor([sign(perms[l]) for l in lab_list], dtype=torch.float)
        report.update({
            "label_purity": purity, "bijection": bool(bijection),
            "homomorphism_pairs": K * K, "homomorphism_hits_newer_on_left": hom_left,
            "homomorphism_hits_newer_on_right": hom_right,
            "character_max_deviation_standard": float((traces - fix).abs().max()),
            "character_max_deviation_sign_twisted": float((traces - sgn * fix).abs().max()),
            "subspace_rank": r,
        })
        iso = bijection and hom_left == K * K
        report["verdict"] = "ISOMORPHIC to the task group" if iso else "not shown isomorphic"
    a.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "codebook"}), flush=True)


if __name__ == "__main__":
    main()
