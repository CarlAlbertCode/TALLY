"""Evaluate a finite executor by composing its integer transition maps."""
import argparse
import json
import pathlib
import sys
import time

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from regenerative_eval import make_problem, task_vocab  # noqa: E402


def compose(table, tokens):
    """State index after every prefix: a Hillis-Steele scan over functions, composed by gather."""
    maps = table[tokens]
    shift, k = 1, maps.shape[-1]
    identity = torch.arange(k).expand(maps.shape[0], 1, k)
    while shift < maps.shape[1]:
        older = torch.cat([identity.expand(-1, shift, -1), maps[:, :-shift]], dim=1)
        maps = torch.gather(maps, 2, older)
        shift *= 2
    return maps


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--certificate", type=pathlib.Path, required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--lengths", default="128:64,8192:32,131072:8,1048576:2")
    ap.add_argument("--chunk", type=int, default=65536)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args()
    cert = json.loads(a.certificate.read_text())
    if not cert.get("certified"):
        raise SystemExit(f"{a.certificate.name}: not certified")
    table = torch.tensor(cert["token_table"], dtype=torch.long)
    readout = torch.tensor(cert["readout"], dtype=torch.long)
    start = int(cert["start_state"])
    a.chunk = min(a.chunk, max(4096, (1 << 22) // table.shape[1]))
    report = {"certificate": a.certificate.name, "task": a.task, "seed": a.seed, "states": table.shape[1],
              "lengths": {}}
    t0 = time.monotonic()
    for spec in a.lengths.split(","):
        L, n = (int(v) for v in spec.split(":"))
        words = make_problem(a.task, task_vocab(a.task), n, L, a.seed + 555)
        hits = positions = 0
        state = torch.full((n,), start, dtype=torch.long)
        for lo in range(0, L, a.chunk):
            tokens = words.inputs[:, lo:lo + a.chunk]
            prefix = compose(table, tokens)
            here = torch.gather(prefix, 2, state.reshape(-1, 1, 1).expand(-1, tokens.shape[1], 1)).squeeze(-1)
            hits += int((readout[here] == words.labels[:, lo:lo + a.chunk]).sum())
            positions += here.numel()
            state = here[:, -1]
        report["lengths"][str(L)] = {"hits": hits, "positions": positions, "accuracy": hits / positions}
        print(f"  L{L:<8d} monoid execution {hits}/{positions} correct", flush=True)
    report["seconds"] = time.monotonic() - t0
    a.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
