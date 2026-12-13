"""Summary of the (arm, task, seed) cells: per-task medians, pooled medians and seed-matched sign tests."""
import argparse
import json
import statistics as st
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORBIT, BASE = "orbit-gdp-nh4", "gated-deltaproduct-nh4-ev1-h4"
TASKS, SEEDS = ("a5", "s5", "a6", "a7"), (12311, 12312, 12313, 12314, 12315)
FIT = 0.99


def sign_p(wins, n):
    return sum(comb(n, k) for k in range(wins, n + 1)) / 2 ** n if n else float("nan")


def load(directory):
    cells = {}
    for p in sorted(Path(directory).glob("PB-*.json")):
        d = json.loads(p.read_text())
        if d.get("status") != "completed":
            continue
        cells[(d["task"], d["arm"], d["lr"], d["seed"])] = d
    return cells


def tail(d, L):
    e = d["evaluation"].get(str(L), {})
    return e.get("tail64")


def summarise(cells, arm, lr="1e-3", tasks=TASKS):
    out = {}
    for task in tasks:
        rows = [c for (t, a, r, s), c in cells.items() if t == task and a == arm and r == lr]
        if not rows:
            continue
        L2 = [tail(c, 2048) for c in rows if tail(c, 2048) is not None]
        L8 = [tail(c, 8192) for c in rows if tail(c, 8192) is not None]
        out[task] = {
            "n": len(rows),
            "fit_L128": sum(1 for c in rows if (tail(c, 128) or 0) >= FIT),
            "L2048_median": st.median(L2) if L2 else None, "L2048_min": min(L2) if L2 else None,
            "L2048_max": max(L2) if L2 else None,
            "L8192_median": st.median(L8) if L8 else None,
            "parameters": rows[0].get("parameters"),
            "any_dirty": any(c.get("git_tree_dirty") for c in rows),
        }
    pooled = [tail(c, 2048) for (t, a, r, s), c in cells.items() if a == arm and r == lr and tail(c, 2048) is not None]
    return {"per_task": out, "pooled_L2048_median": st.median(pooled) if pooled else None, "n": len(pooled),
            "fit_L128_total": sum(v["fit_L128"] for v in out.values())}


def paired(cells, arm, versus=ORBIT, lr="1e-3"):
    wins = losses = ties = 0
    diffs = []
    for task in TASKS:
        for seed in SEEDS:
            a, b = cells.get((task, versus, lr, seed)), cells.get((task, arm, lr, seed))
            if not a or not b or tail(a, 2048) is None or tail(b, 2048) is None:
                continue
            d = tail(a, 2048) - tail(b, 2048)
            diffs.append({"task": task, "seed": seed, "orbit_minus_arm": d})
            wins, losses, ties = wins + (d > 0), losses + (d < 0), ties + (d == 0)
    n = wins + losses
    return {"pairs": len(diffs), "orbit_wins": wins, "orbit_losses": losses, "ties": ties,
            "sign_p_one_sided": sign_p(wins, n), "diffs": diffs}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--directory", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    cells = load(args.directory)
    report = {"completed_cells": len(cells),
              "recount_mismatches": [list(k) for k, c in cells.items()
                                     if any(e.get("recount_matches_printed") is False for e in c["evaluation"].values())],
              "dirty_cells": [list(k) for k, c in cells.items() if c.get("git_tree_dirty")],
              "arms": {}, "paired_vs_orbit": {}}
    for arm in (ORBIT, BASE, "orbit-gdp-nh4-b1p99", "orbit-gdp-nh4-dense", "orbit-gdp-nh4-1refl", "lstm-h80", "mamba2-h8"):
        s = summarise(cells, arm)
        if s["n"]:
            report["arms"][arm] = s
            if arm != ORBIT:
                report["paired_vs_orbit"][arm] = paired(cells, arm)
    for lr in ("3e-4", "3e-3"):
        s = summarise(cells, BASE, lr=lr, tasks=("a5", "s5"))
        if s["n"]:
            report["arms"][f"{BASE}@lr{lr}"] = s
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    for arm, v in report["arms"].items():
        print(f"  {arm:40s} fits {v['fit_L128_total']}/{v['n']}  pooled L2048 median {v['pooled_L2048_median']:.4f}")


if __name__ == "__main__":
    main()
