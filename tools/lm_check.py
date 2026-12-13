"""Byte-level language modelling on WikiText-2, with and without the transport."""
import argparse
import json
import math
import os
import pathlib
import sys
import time

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from zoology.config import ModelConfig  # noqa: E402
from zoology.experiments.architectures import ARCHITECTURES  # noqa: E402
from zoology.model import LanguageModel  # noqa: E402


def load(data, split):
    return torch.from_numpy(np.frombuffer((data / f"wikitext2-{split}.bytes").read_bytes(), dtype=np.uint8).astype(np.int64))


@torch.no_grad()
def bits_per_byte(model, text, window, dev, batch=8):
    n = (len(text) - 1) // window
    total, count = 0.0, 0
    for i in range(0, n, batch):
        idx = torch.arange(i, min(i + batch, n))
        starts = idx * window
        x = torch.stack([text[s:s + window] for s in starts]).to(dev)
        y = torch.stack([text[s + 1:s + window + 1] for s in starts]).to(dev)
        logits = model(x).float()
        total += float(torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1),
                                                         reduction="sum"))
        count += y.numel()
    return total / count / math.log(2)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=pathlib.Path, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--save", type=pathlib.Path, default=None, help="also save the trained model (with its config)")
    a = ap.parse_args()
    arm = os.environ["ARM"]
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = a.device
    cfg = ModelConfig(block_type="TransformerBlock", vocab_size=256, d_model=a.d_model, n_layers=a.layers,
                      sequence_mixer=ARCHITECTURES[arm](a.d_model), max_position_embeddings=0, name=arm)
    model = LanguageModel(cfg).to(dev)
    params = sum(p.numel() for p in model.parameters())
    train, val, test = load(a.data, "train"), load(a.data, "validation"), load(a.data, "test")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.1, betas=(0.9, 0.95))
    warm = 100
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
    g = torch.Generator().manual_seed(a.seed)
    curve, t0 = [], time.monotonic()
    model.train()
    for step in range(a.steps):
        starts = torch.randint(0, len(train) - a.window - 1, (a.batch,), generator=g)
        x = torch.stack([train[s:s + a.window] for s in starts]).to(dev)
        y = torch.stack([train[s + 1:s + a.window + 1] for s in starts]).to(dev)
        logits = model(x).float()
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 250 == 0 or step == a.steps - 1:
            curve.append([step, float(loss) / math.log(2)])
            print(f"  step {step:5d}  train bits/byte {float(loss) / math.log(2):.4f}", flush=True)
    model.eval()
    report = {"arm": arm, "seed": a.seed, "parameters": params, "steps": a.steps, "batch": a.batch,
              "window": a.window, "d_model": a.d_model, "layers": a.layers, "lr": a.lr, "train_curve": curve,
              "train_seconds": time.monotonic() - t0,
              "val_bpb": bits_per_byte(model, val, a.window, dev),
              "test_bpb": bits_per_byte(model, test, a.window, dev),
              "val_bpb_2048": bits_per_byte(model, val, 2048, dev, batch=2)}
    print(f"  {arm} seed {a.seed}: val {report['val_bpb']:.4f}  test {report['test_bpb']:.4f}  "
          f"val@2048 {report['val_bpb_2048']:.4f} bits/byte  ({params:,} parameters)", flush=True)
    a.out.write_text(json.dumps(report, indent=2) + "\n")
    if a.save:
        torch.save({"config": {"model": cfg.model_dump()}, "state_dict": model.state_dict()}, a.save)


if __name__ == "__main__":
    main()
