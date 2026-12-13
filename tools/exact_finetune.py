"""Install a checkpoint's certified frame in the exact layer, fine-tune it, and evaluate at long lengths."""
import argparse
import copy
import json
import pathlib
import sys
import time

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from permframe import certified_state_count  # noqa: E402
from permframe_certify import layer0_operators, token_count  # noqa: E402
from regenerative_eval import load_model, make_problem, predict, segment_inner_mixers, task_order, task_vocab  # noqa: E402
from zoology.config import ModelConfig  # noqa: E402
from zoology.experiments.architectures import ARCHITECTURES  # noqa: E402
from zoology.mixers.tally_exact import ExactOrbitField  # noqa: E402
from zoology.mixers.tally_orbit import prototype_collapse_loss  # noqa: E402
from zoology.model import LanguageModel  # noqa: E402
from zoology.utils import set_determinism  # noqa: E402


def build_exact(reference_config, dev):
    """The same model with its transport replaced by the exact-execution field."""
    cfg = copy.deepcopy(reference_config)
    if cfg["sequence_mixer"].get("kwargs", {}).get("context_kernel"):

        cfg["sequence_mixer"]["name"] = "zoology.mixers.tally_exact.ExactOrbitField"
    else:
        cfg["sequence_mixer"] = ARCHITECTURES["orbit-gdp-nh4-exact"](cfg["d_model"]).model_dump()
    model = LanguageModel(ModelConfig(**cfg))
    return model.to(dev)


def accuracy(model, task, vocab, seed, lengths, segment):
    out = {}
    segment_inner_mixers(model, segment)
    with torch.no_grad():
        for L, n in lengths:
            pr = make_problem(task, vocab, n, L, seed + 555)
            hit = torch.zeros(L, dtype=torch.long)
            for i in range(n):
                hit += (predict(model, pr.inputs[i:i + 1].cuda()).cpu() == pr.labels[i:i + 1]).long().sum(0)
            out[str(L)] = {"hits": int(hit.sum()), "positions": n * L, "tail64": int(hit[-64:].sum()) / (n * min(64, L)),
                           "accuracy": int(hit.sum()) / (n * L)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=pathlib.Path)
    ap.add_argument("--certificate", type=pathlib.Path)
    ap.add_argument("--from-scratch", action="store_true",
                    help="train the exact layer from random initialisation on a canonical simplex frame (no checkpoint)")
    ap.add_argument("--rank", type=int, default=4, help="from-scratch: frame rank (a regular simplex of rank+1 axes)")
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--frame-weight", type=float, default=1.0,
                    help="weight on the frame-consistency penalty that keeps the operators near their snapped images")
    ap.add_argument("--collapse-weight", type=float, default=0.0,
                    help="state collapse (Eq. 2) on layer 0's continuous transport state")
    ap.add_argument("--collapse-tau", type=float, default=0.1)
    ap.add_argument("--collapse-state", choices=("continuous", "exact"), default="continuous",
                    help="the state the collapse loss sees: the continuous scan, or the exact forward state")
    ap.add_argument("--examples", type=int, default=20000)
    ap.add_argument("--train-length", type=int, default=128,
                    help="length of the fine-tuning words (the later layers see the exact state at this range)")
    ap.add_argument("--lengths", default="128:64,8192:32,131072:8,1048576:2")
    ap.add_argument("--inner-segment", type=int, default=131072)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args()
    set_determinism(a.seed)
    dev = "cuda"
    cert = None
    if not a.from_scratch:
        cert = json.loads(a.certificate.read_text())
        if not cert.get("certified"):
            raise SystemExit(f"{a.certificate.name}: not certified; nothing to install")
    lengths = [tuple(int(v) for v in spec.split(":")) for spec in a.lengths.split(",")]
    order = task_order(a.task)
    vocab = task_vocab(a.task)

    report = {"task": a.task, "seed": a.seed, "steps": a.steps, "lr": a.lr, "batch": a.batch,
              "frame_weight": a.frame_weight, "from_scratch": a.from_scratch, "collapse_weight": a.collapse_weight,
              "collapse_tau": a.collapse_tau, "collapse_state": a.collapse_state, "train_length": a.train_length}
    if a.from_scratch:
        from permframe import regular_simplex
        from zoology.experiments import iclr_protocol as Proto
        cfg = dict(block_type="TransformerBlock", vocab_size=vocab, d_model=Proto.D_MODEL, n_layers=Proto.N_LAYERS,
                   sequence_mixer=ARCHITECTURES["orbit-gdp-nh4-exact"](Proto.D_MODEL).model_dump(),
                   max_position_embeddings=0, name="orbit-gdp-nh4-exact")
        model = LanguageModel(ModelConfig(**cfg)).to(dev)
        field = [m for m in model.modules() if isinstance(m, ExactOrbitField)][0]
        V = torch.eye(field.dim, dtype=torch.float32)[:, :a.rank]
        field.set_frame(V, regular_simplex(a.rank + 1).float())
        report.update(frame_axes=a.rank + 1, checkpoint="(random initialisation)")
    else:
        original = load_model(a.checkpoint, "", a.task, dev)
        report.update(checkpoint=a.checkpoint.name, frame_axes=len(cert["token_permutations"][0]),
                      original=accuracy(original, a.task, vocab, a.seed, lengths, a.inner_segment))
        del original
        torch.cuda.empty_cache()
        ck = torch.load(a.checkpoint, map_location="cpu")
        model = build_exact(ck["config"]["model"], dev)
        missing, unexpected = model.load_state_dict(ck["state_dict"], strict=False)
        assert not unexpected, f"unexpected keys: {unexpected}"
        field = [m for m in model.modules() if isinstance(m, ExactOrbitField)][0]
        field.set_frame(torch.tensor(cert["subspace"], dtype=torch.float32),
                        torch.tensor(cert["frame"], dtype=torch.float32))
        model.eval()
        report["installed"] = accuracy(model, a.task, vocab, a.seed, lengths, a.inner_segment)
        report["snap_residual_installed"] = field.last_snap_residual


    data = make_problem(a.task, vocab, a.examples, a.train_length, a.seed)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.1)
    loss_fn = torch.nn.CrossEntropyLoss()
    model.train()
    segment_inner_mixers(model, 0)
    t0, losses = time.monotonic(), []
    for step in range(a.steps):
        i = torch.randint(0, a.examples - a.batch, (1,)).item()
        x, y = data.inputs[i:i + a.batch].to(dev), data.labels[i:i + a.batch].to(dev)
        loss = loss_fn(model(x).reshape(-1, vocab), y.reshape(-1))
        if a.frame_weight:
            loss = loss + a.frame_weight * field.frame_penalty()
        if a.collapse_weight:
            seen = field.last_continuous if a.collapse_state == "continuous" else field.last_forward_state
            loss = loss + a.collapse_weight * prototype_collapse_loss(seen, y, a.collapse_tau)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss))
    model.eval()
    report["fine_tune_seconds"] = time.monotonic() - t0
    report["loss_first_last"] = [sum(losses[:10]) / 10, sum(losses[-10:]) / 10]
    report["fine_tuned"] = accuracy(model, a.task, vocab, a.seed, lengths, a.inner_segment)
    report["snap_residual_fine_tuned"] = field.last_snap_residual

    with torch.no_grad():
        _, ops, _, _ = layer0_operators(model, token_count(a.task))
        V, P = field.subspace.double().cpu(), field.frame.double().cpu()
        acts = V.T @ ops.cpu() @ V
        score = torch.einsum("ri,trj->tij", P, acts @ P)
        idx = score.abs().argmax(-2)
        sign = torch.sign(torch.gather(score, -2, idx.unsqueeze(-2)).squeeze(-2))
        sign = torch.where(sign == 0, torch.ones_like(sign), sign)
        report["certified_states_after"] = certified_state_count(idx, sign)
        report["token_maps_after"] = idx.tolist()
    a.out.write_text(json.dumps(report, indent=2) + "\n")
    for k in ("original", "installed", "fine_tuned"):
        if k not in report:
            continue
        print(f"  {k:11s} " + "  ".join(f"L{L}: {report[k][str(L)]['tail64']:.4f}" for L, _ in lengths), flush=True)
    before = report.get("snap_residual_installed")
    print(f"  states carried by the transport after training: {report['certified_states_after']}", flush=True)
    print(f"  loss {report['loss_first_last'][0]:.4f} -> {report['loss_first_last'][1]:.4f}; snap residual "
          f"{'—' if before is None else f'{before:.4f}'} -> {report['snap_residual_fine_tuned']:.4f}", flush=True)


if __name__ == "__main__":
    main()
