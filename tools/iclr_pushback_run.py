"""Train one (arm, task, seed) cell with tools/wordproblem_long.py and record the checkpoint and exact hit counts."""
import argparse
import contextlib
import hashlib
import io
import json
import os
import re
import runpy
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from zoology.experiments.architectures import ARCHITECTURES  # noqa: E402

TASKS = ("a5", "s5", "a6", "a7", "a8", "s8")
HASHED = ("tools/iclr_pushback_run.py", "tools/wordproblem_long.py", "zoology/train.py", "zoology/data/word_problems.py",
          "zoology/experiments/architectures.py", "zoology/mixers/tally_orbit.py", "zoology/mixers/rnn_baselines.py")


class Tee(io.TextIOBase):
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
        return len(s)

    def flush(self):
        for st in self.streams:
            st.flush()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=sorted(ARCHITECTURES), required=True)
    p.add_argument("--task", choices=TASKS, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--lr", default="1e-3")
    p.add_argument("--lengths", default="128,2048,8192")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()
    if os.environ.get("ZOOLOGY_STRICT_DETERMINISM") != "1" or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise SystemExit("set ZOOLOGY_STRICT_DETERMINISM=1 and CUBLAS_WORKSPACE_CONFIG=:4096:8")

    name = f"PB-{args.task}-{args.arm}-lr{args.lr}-s{args.seed}" + (f"-B{args.batch}" if args.batch != 64 else "")
    out = args.out_dir / name
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.with_suffix(".json").exists() or out.with_suffix(".pt").exists():
        raise SystemExit(f"refusing to overwrite {name}")

    from zoology import train as training
    from zoology.local_logger import _git_revision, _git_tree_dirty

    state = {
        "status": "running", "arm": args.arm, "task": args.task, "seed": args.seed, "lr": args.lr, "batch": args.batch,
        "lengths": [int(v) for v in args.lengths.split(",")],
        "commit": _git_revision(),
        "git_tree_dirty": _git_tree_dirty(),
        "source_sha256": {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in HASHED},
        "selection": "minimum L128 validation loss; later ties", "command": sys.argv[:], "evaluation": {},
    }
    out.with_suffix(".json").write_text(json.dumps(state, indent=2) + "\n")
    begin = time.monotonic()
    original_train, original_fit = training.train, training.Trainer.fit

    def train(config):
        config.run_id = name
        state["config"] = config.model_dump(mode="json")
        original_train(config)

    def fit(trainer):
        original_fit(trainer)
        ckpt = {"state_dict": {k: v.detach().cpu().clone() for k, v in trainer.model.state_dict().items()},
                "config": state["config"]}
        torch.save(ckpt, out.with_suffix(".pt"))
        state["checkpoint_sha256"] = hashlib.sha256(out.with_suffix(".pt").read_bytes()).hexdigest()
        state["parameters"] = sum(q.numel() for q in trainer.model.parameters())

    training.train, training.Trainer.fit = train, fit
    os.environ["BATCH"] = str(args.batch)
    argv, buf = sys.argv[:], io.StringIO()
    try:
        sys.argv = [str(ROOT / "tools/wordproblem_long.py"), args.arm, str(args.seed), args.task, args.lr, args.lengths]
        with contextlib.redirect_stdout(Tee(sys.stdout, buf)):
            g = runpy.run_path(sys.argv[0], run_name="__main__")
    finally:
        sys.argv = argv
        training.train, training.Trainer.fit = original_train, original_fit

    printed = {int(m.group(1)): {"acc": float(m.group(2)), "tail64": float(m.group(3))}
               for m in re.finditer(r"L(\d+)\s+acc ([0-9.]+)\s+last-64 ([0-9.]+)", buf.getvalue())}
    model, dev = g["model"], g["dev"]
    for L in state["lengths"]:
        pr = g["build_word_problem"](group=args.task, vocab_size=g["VOCAB"], num_examples=64,
                                     input_seq_len=L, seed=args.seed + 555)
        x, y = pr.inputs.to(dev), pr.labels.to(dev)
        hit = None
        for step in (8, 4, 2, 1):
            try:
                hit = torch.zeros(L, dtype=torch.long, device=dev)
                with torch.no_grad():
                    for i in range(0, 64, step):
                        hit += (model(x[i:i + step]).argmax(-1) == y[i:i + step]).long().sum(0)
                break
            except torch.cuda.OutOfMemoryError:
                hit = None
                torch.cuda.empty_cache()
        if hit is None:
            state["evaluation"][str(L)] = {"status": "oom"}
            continue
        hit = hit.cpu()
        total, tail = int(hit.sum()), int(hit[-64:].sum())
        acc, t64 = total / (64 * L), tail / (64 * min(64, L))
        rec = {"hits": total, "positions": 64 * L, "tail64_hits": tail, "tail64_positions": 64 * min(64, L),
               "accuracy": acc, "tail64": t64, "printed": printed.get(L)}
        if L in printed:
            rec["recount_matches_printed"] = round(acc, 4) == printed[L]["acc"] and round(t64, 4) == printed[L]["tail64"]
        state["evaluation"][str(L)] = rec

    state.update(status="completed", elapsed_seconds=time.monotonic() - begin)
    out.with_suffix(".json").write_text(json.dumps(state, indent=2) + "\n")


if __name__ == "__main__":
    main()
