"""Run the registered amendments to the noise tolerant comparison.

The robust arm with the confidence gate removed -- every present entry counts; every other setting frozen -- on the same
checkpoint, witness and fresh sequences as tools/compare_extraction.py, evaluated the same way. The gate is changed only
inside this process (robust_extract.CONF = 0), so the original code and records remain unchanged. The internal arms are
not rerun; they remain in the original comparison record.

Amendment R2 (mode "r2") uses the same arm with the rho grid extended to 0.6, and checks the structure of
every candidate -- not only the selected one -- checked against the group after recovery.

Usage:  python tools/compare_amend.py <group> <seed> [r1|r2]
"""
import json, pathlib, sys, time

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
WIDE_GRID = (0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6)


def main():
    import tools.robust_extract as R
    from tools.compare_extraction import FRESH, LENS, LR, score
    from tools.compile_control import SHORT
    from tools.compile_select import WITNESS_N, WITNESS_SEED
    from tools.scale_pipeline import Stage, build_model_for
    from tools.synthetic_teachers import group_automaton
    from zoology.data.word_problems import build_group, build_word_problem
    R.CONF = 0.0
    group, seed = sys.argv[1], int(sys.argv[2])
    mode = sys.argv[3] if len(sys.argv) > 3 else "r1"
    grid, name = (R.RHO_GRID, "robust_nogate") if mode == "r1" else (WIDE_GRID, "robust_wide")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = ROOT / "checkpoints" / f"orbit-gdp-{group}-lr{LR[group]}-s{seed}.pt"
    model, vocab = build_model_for(group, dev)
    model.load_state_dict(torch.load(ckpt, map_location=dev), strict=True)
    n_tok = len(build_group(group)[1]) + 1
    T, s0 = group_automaton(group)
    teacher = R.ModelTeacher(model, dev)
    W = torch.randint(0, n_tok, (WITNESS_N, SHORT), generator=torch.Generator().manual_seed(WITNESS_SEED)).numpy()
    ref = teacher.predict(W)
    fresh = {L: build_word_problem(group=group, vocab_size=vocab, num_examples=64 if L <= 32768 else 16,
                                   input_seq_len=L, seed=seed + FRESH) for L in LENS}
    X = {L: fresh[L].inputs.numpy() for L in LENS}
    Y = {L: fresh[L].labels.numpy() for L in LENS}
    tref = {L: teacher.predict(X[L]) for L in LENS}
    rec = {"group": group, "seed": seed, "order": int(T.shape[1]), "arms": {},
           "amendment": "R1: conf = 0" if mode == "r1" else "R2: conf = 0, rho grid to 0.6"}
    print(f"\n### amendment {mode.upper()}  {ckpt.name}  group {group} ({T.shape[1]} states)  seed {seed}", flush=True)
    prof = {}
    with Stage("extract", prof):
        r = R.extract(teacher, n_tok, W, ref, faithful=False, dev=dev, verbose=True, rho_grid=grid)
    cands = [{k: c.get(k) for k in ("rho", "K", "status", "consistency", "missing", "agree")} for c in r["candidates"]]
    if mode == "r2":                                           # every candidate's structure, after recovery
        for c, d in zip(r["candidates"], cands):
            if c.get("K") is not None:
                d["structure"] = R.structure(c, r["table"], T, s0)
                print(f"    rho {c['rho']}: K {c['K']}  bijective {d['structure']['bijective']}  transitions "
                      f"{d['structure']['transitions_correct']:.4f}", flush=True)
    for rule in ("primary", "secondary"):
        sel = r[rule]
        arm = {"rule": "k1b" if rule == "primary" else "relative", "tokens": r["tokens"], "rows": r["rows"],
               "wall_s": prof["extract"]["wall_s"], "peak_rss_mb": prof["extract"]["peak_rss_mb"],
               "peak_cuda_mb": prof["extract"]["peak_cuda_mb"], "candidates": cands, "reads_weights": False}
        if sel is None:
            arm.update(status="no table selected")
        else:
            arm.update(status="ok", rho=sel["rho"], K=sel["K"], consistency=sel["consistency"], missing=sel["missing"],
                       agree_witness=sel["agree"], structure=R.structure(sel, r["table"], T, s0),
                       storage_bytes=int(sel["delta"].size + sel["out"].size) * 4)
            for L in LENS:
                t1 = time.perf_counter()
                pred = R.run_automaton(sel["delta"], sel["out"], sel["j0"], X[L])
                arm[str(L)] = score(pred, Y[L], tref[L])
                arm[str(L)]["inference_s_per_seq"] = (time.perf_counter() - t1) / len(X[L])
        rec["arms"][f"{name}_{arm['rule']}"] = arm
    for k, a in rec["arms"].items():
        if a["status"] != "ok":
            print(f"  {k:<24} {a['status']}   tokens {a['tokens'] / 1e6:.2f}M  {a['wall_s']:.0f}s", flush=True)
            continue
        s = a["structure"]
        print(f"  {k:<24} K {a['K']:>5}  bijective {s['bijective']}  transitions {s['transitions_correct']:.4f}"
              f"  outputs {s['outputs_correct']:.4f}   L2048 err {a['2048']['errors']:>6d}   L131072 err "
              f"{a['131072']['errors']:>7d} (tail {a['131072']['tail_errors']})  agree-teacher@2048 "
              f"{a['2048']['agree_teacher']:.4f}   tokens {a['tokens'] / 1e6:.2f}M  {a['wall_s']:.0f}s", flush=True)
    out = ROOT / "results" / f"COMPARE-{mode.upper()}-{group}-orbit-gdp-s{seed}.json"
    out.write_text(json.dumps(rec, indent=2, default=float))
    print(f"  wrote {out.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
