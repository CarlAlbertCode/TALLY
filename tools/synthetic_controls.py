"""Synthetic controls for the noise tolerant comparison.

The exact group automaton with persistent errors of each kind (tools/synthetic_teachers.py) at rates matched to the A7
teachers and above, extracted by both black-box arms with the budgets in tools/robust_extract.py and the internal
method's witness words. Ground truth is used only after extraction: structural diagnostics, and correctness on 64 fresh
sequences of length 2,048.

Usage:  python tools/synthetic_controls.py [group]
"""
import json, pathlib, sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
KINDS_RATES = [("exact", 0.0)] + [(k, r) for k in ("flip", "input", "state", "context") for r in (0.001, 0.003, 0.01)]


def summarise(sel, r, exact, X, Y, refX):
    from tools.robust_extract import run_automaton, structure
    if sel is None:
        return None
    pred = run_automaton(sel["delta"], sel["out"], sel["j0"], X)
    return {"rho": sel["rho"], "K": sel["K"], "agree_witness": sel["agree"], "consistency": sel["consistency"],
            "missing": sel["missing"], "errors_vs_truth": int((pred != Y).sum()), "positions": int(Y.size),
            "agree_teacher_fresh": float((pred == refX).mean()), **structure(sel, r["table"], exact.T, exact.s0)}


def main():
    from tools.compile_control import SHORT
    from tools.compile_select import WITNESS_N, WITNESS_SEED
    from tools.robust_extract import extract
    from tools.synthetic_teachers import SyntheticTeacher
    group = sys.argv[1] if len(sys.argv) > 1 else "a7"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    exact = SyntheticTeacher(group)
    nt = exact.nt
    W = torch.randint(0, nt, (WITNESS_N, SHORT), generator=torch.Generator().manual_seed(WITNESS_SEED)).numpy()
    X = np.random.default_rng(999).integers(0, nt, (64, 2048))
    Y = exact.run(X)
    print(f"\n### synthetic controls  group {group}  states {exact.K}  tokens {nt}")
    rows = []
    for kind, rate in KINDS_RATES:
        t = SyntheticTeacher(group, kind, rate, seed=7)
        ref, refX = t.predict(W), t.predict(X)
        terr = int((refX != Y).sum())
        for arm in ("robust", "faithful"):
            print(f"  -- {kind} {rate} {arm}", flush=True)
            r = extract(t, nt, W, ref, faithful=(arm == "faithful"), dev=dev, verbose=True)
            cands = [{k: c.get(k) for k in ("rho", "K", "status", "consistency", "missing", "agree")}
                     for c in r["candidates"]]
            row = {"kind": kind, "rate": rate, "arm": arm, "teacher_errors_fresh": terr, "tokens": r["tokens"],
                   "rows": r["rows"], "wall_s": r["wall_s"], "candidates": cands,
                   "primary": summarise(r["primary"], r, exact, X, Y, refX),
                   "secondary": summarise(r["secondary"], r, exact, X, Y, refX)}
            rows.append(row)
            ks = " ".join(f"{c['rho']}:{c['K'] if c['K'] is not None else 'over'}{'' if c['status'] == 'ok' else '*'}"
                          for c in cands)
            sel = lambda x: ("none" if x is None else
                             f"K={x['K']} bij={x['bijective']} trans={x['transitions_correct']:.4f} "
                             f"out={x['outputs_correct']:.4f} err={x['errors_vs_truth']}")
            print(f"  {kind:<7} {rate:<6} {arm:<8} teacher err {terr:>6}  [{ks}]  "
                  f"primary {sel(row['primary'])}  secondary {sel(row['secondary'])}  "
                  f"tokens {r['tokens'] / 1e6:.1f}M  {r['wall_s']:.0f}s", flush=True)
    out = ROOT / "results" / f"SYNTH-{group}.json"
    out.write_text(json.dumps(rows, indent=2, default=float))
    print(f"  wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
