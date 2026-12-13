"""Summary of the regenerative-scan evaluation of the 20 confirmation checkpoints (REGEN-<task>-orbit-gdp-nh4-s<seed>.json)."""
import argparse
import json
import statistics as st
from pathlib import Path

TASKS, SEEDS = ("a5", "s5", "a6", "a7"), (12311, 12312, 12313, 12314, 12315)
ORDER = {"a5": 60, "s5": 120, "a6": 360, "a7": 2520}


def tail(d, L, mode):
    return d["lengths"].get(str(L), {}).get(mode, {}).get("tail64")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--directory", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    cells = {}
    for t in TASKS:
        for s in SEEDS:
            p = a.directory / f"REGEN-{t}-orbit-gdp-nh4-s{s}.json"
            if p.exists():
                cells[(t, s)] = json.loads(p.read_text())
    rows = []
    for (t, s), d in sorted(cells.items()):
        certified = [k for k, f in enumerate(d["fields"]) if f.get("regenerated")]
        rows.append({
            "task": t, "seed": s, "certified_fields": certified,
            "nontrivial_certified_fields": [k for k in certified if d["fields"][k].get("codebook_size") != 1],
            "segment_check": d.get("segment_check"),
            "codebook_sizes": [f.get("codebook_size") for f in d["fields"]],
            "subspace_ranks": [f.get("subspace_rank") for f in d["fields"]],
            "closure_over_margin": [None if "closure_residual" not in f else f["closure_residual"] / f["margin_half_min_distance"]
                                    for f in d["fields"]],
            "character_norms": [f.get("diagnostic_character_norm") for f in d["fields"]],
            "element_label_pairs": [f.get("diagnostic_codebook_label_pairs") for f in d["fields"]],
            "last64": {L: {m: v["tail64"] for m, v in modes.items()} for L, modes in d["lengths"].items()},
        })
    cert = [r for r in rows if r["certified_fields"]]
    cert_nontrivial = [r for r in rows if r["nontrivial_certified_fields"]]
    layer0_sizes_ok = all(
        cells[(r["task"], r["seed"])]["fields"][0]["codebook_size"] == ORDER[r["task"]]
        for r in cert if 0 in r["certified_fields"])
    regen_1m = [tail(cells[(r["task"], r["seed"])], 1048576, "regen") for r in rows]
    project_1m = [tail(cells[(r["task"], r["seed"])], 1048576, "project") for r in rows]
    plain_131k = [tail(cells[(r["task"], r["seed"])], 131072, "plain") for r in rows]
    n = len(rows)
    report = {"cells": n, "certified": len(cert), "certified_nontrivial": len(cert_nontrivial),
              "segment_check_regen_differences": sum((r["segment_check"] or {}).get("modes", {}).get("regen", {}).get("differing_predictions", 0) for r in rows),
              "segment_check_regen_positions": sum((r["segment_check"] or {}).get("modes", {}).get("regen", {}).get("positions", 0) for r in rows), "layer0_codebook_sizes_equal_group_order": layer0_sizes_ok,
              "regen_1m_at_least_99": sum(v is not None and v >= 0.99 for v in regen_1m),
              "project_1m_at_most_10": sum(v is not None and v <= 0.10 for v in project_1m),
              "plain_131k_median": st.median(plain_131k) if plain_131k and None not in plain_131k else None,
              "rows": rows}
    a.out.write_text(json.dumps(report, indent=2) + "\n")
    for r in rows:
        l = r["last64"]
        get = lambda L, m: l.get(str(L), {}).get(m)
        fmt = lambda v: "  —   " if v is None else f"{v:.4f}"
        print(f"  {r['task']} s{r['seed']}  cert {r['certified_fields']}  |C| {r['codebook_sizes']}  rank {r['subspace_ranks']}  "
              f"regen 128/8k/131k/1M {fmt(get(128,'regen'))} {fmt(get(8192,'regen'))} {fmt(get(131072,'regen'))} {fmt(get(1048576,'regen'))}  "
              f"project 1M {fmt(get(1048576,'project'))}  plain 131k {fmt(get(131072,'plain'))}")


if __name__ == "__main__":
    main()
