"""Recovery by short data witness selection (K1b / K3b).

Select the smallest table satisfying fixed witness tests and reserved short validation data.
The constants below were fixed before evaluation:

  GRID            30 log spaced tolerances in [1e-6, 1]
  WITNESS         256 random words of length 128, seed 424242 (used nowhere else)
  THRESH          the compiled model must reproduce the ORIGINAL model's own predictions at
                  >= 99.9% of witness positions -- agreement with the model, not ground truth
  selection       smallest table among passing tolerances; ties -> first in grid order

Only the model and short words are used. No group table, no labels at any length.

Usage:  python tools/compile_select.py <checkpoint.pt> <seed> [L1,L2,...]
"""
import json, pathlib, sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.compile_control import (GROUP, SHORT, Compiled, build_model, consistency, evaluate,
                                   recover, token_operators)

GRID = tuple(float(t) for t in np.logspace(-6, 0, 30))
WITNESS_SEED, WITNESS_N, THRESH = 424242, 256, 0.999


def select(Q, start, witness, grid=GRID):
    """Smallest consistent table whose witness agreement is >= THRESH, and the full search log.

    `witness(reps, table)` returns the fraction of witness positions on which the compiled model
    agrees with the reference. The smallest-table rule relies on the witness to reject tables that
    merged too much, which is why the witness is mandatory rather than optional.
    """
    best, log = None, []
    for tol in grid:
        got = recover(Q, start, tol)
        if got is None:
            log.append({"tol": tol, "K": None, "status": "over budget"})
            continue
        reps, table, _ = got
        eta, delta_min = consistency(Q, reps, table)
        if not eta < delta_min / 2:
            log.append({"tol": tol, "K": int(reps.shape[0]), "status": "inconsistent"})
            continue
        agree = witness(reps, table)
        log.append({"tol": tol, "K": int(reps.shape[0]), "status": "ok", "agree": agree,
                    "eta": eta, "Delta": delta_min})
        if agree >= THRESH and (best is None or reps.shape[0] < best[1].shape[0]):
            best = (tol, reps, table)
    return best, log


def main():
    from zoology.mixers.tally_orbit import OrbitField
    ckpt, seed = sys.argv[1], int(sys.argv[2])
    lens = [int(v) for v in (sys.argv[3] if len(sys.argv) > 3 else "128,2048,32768,131072").split(",")]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, vocab = build_model(dev)
    model.load_state_dict(torch.load(ckpt, map_location=dev), strict=True)
    name0, orbit = [(n, m) for n, m in model.named_modules() if isinstance(m, OrbitField)][0]
    n_tok = 3
    Q, spread, _ = token_operators(model, orbit, n_tok, dev)
    Q = Q.cpu()
    start = orbit.start.detach().double().cpu()
    start = start / start.norm()

    x = torch.randint(0, n_tok, (WITNESS_N, SHORT),
                      generator=torch.Generator().manual_seed(WITNESS_SEED)).to(dev)
    with torch.no_grad():
        ref = torch.cat([model(x[i:i + 32]).argmax(-1) for i in range(0, WITNESS_N, 32)])

    def witness(reps, table):
        with torch.no_grad():
            V = orbit.read(orbit.state_norm(reps.float().to(dev)))
            comp = Compiled(orbit, table.to(dev), V, 0)
            comp.install()
            outs = []
            try:
                for i in range(0, WITNESS_N, 32):
                    comp.ids = x[i:i + 32]
                    outs.append(model(x[i:i + 32]).argmax(-1))
            finally:
                comp.remove()
        return float((torch.cat(outs) == ref).float().mean())

    best, log = select(Q, start, witness)
    print(f"\n### select  {ckpt}  seed {seed}  grid {len(GRID)} tolerances  witness n={WITNESS_N} "
          f"seed {WITNESS_SEED}  thresh {THRESH}")
    for r in log:
        extra = f"  agree {r['agree']:.4f}  eta {r['eta']:.2e}  Delta {r['Delta']:.2e}" if r["status"] == "ok" else ""
        print(f"  tol {r['tol']:.2e}  K {str(r['K']):>4}  {r['status']}{extra}")
    rec = {"checkpoint": ckpt, "seed": seed, "grid": list(GRID), "witness_seed": WITNESS_SEED,
           "thresh": THRESH, "log": log}
    if best is None:
        rec["K1b"] = "FAIL: no tolerance passed the witness test"
        print("  K1b FAILED for this model: no table passes the witness test")
    else:
        tol, reps, table = best
        with torch.no_grad():
            V = orbit.read(orbit.state_norm(reps.float().to(dev)))
        comp = Compiled(orbit, table.to(dev), V, 0)
        comp.install()
        rows = {L: evaluate(model, L, seed, vocab, dev, comp=comp) for L in lens}
        comp.remove()
        prior = json.loads((ROOT / "results" / f"COMPILE-{GROUP}-orbit-gdp-s{seed}.json").read_text())["rows"]
        print(f"\n  selected tol {tol:.2e}  K={reps.shape[0]}")
        print(f"  {'L':>8} {'x':>5}   {'O acc':>7} {'O tail':>7}   {'C acc':>7} {'C tail':>7}")
        for L in lens:
            o = prior.get(f"O{L}", [float('nan')] * 3)
            print(f"  L{L:<7d} {L // SHORT:>4}x   {o[0]:>7.4f} {o[1]:>7.4f}   "
                  f"{rows[L][0]:>7.4f} {rows[L][1]:>7.4f}")
        rec.update(selected_tol=tol, K=int(reps.shape[0]),
                   rows={f"C{L}": list(v) for L, v in rows.items()})
    out = ROOT / "results" / f"SELECT-{GROUP}-orbit-gdp-s{seed}.json"
    out.write_text(json.dumps(rec, indent=2, default=float))
    print(f"\n  wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
