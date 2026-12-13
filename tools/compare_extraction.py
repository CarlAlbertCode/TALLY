"""Run the noise tolerant extraction comparison on one trained checkpoint.

Arms, none of which sees target labels, the group table or the true state count during recovery:
  internal   automatic repair under the registered K1b rule, and the same method
             under the relative rule, recomputed here only where that rule selects a different table
  robust     tools/robust_extract.py, robust arm
  faithful   tools/robust_extract.py, WL*-faithful arm
All three are evaluated on fresh sequences (data seed offset +999): overall and tail errors against the benchmark labels,
kept separate from agreement with the imperfect teacher. Costs: extraction wall time, queried tokens, peak memory, inference
time, total deployed storage. Structure is checked against the true group only after recovery.

Usage:  python tools/compare_extraction.py <group> <seed>
"""
import json, pathlib, sys, time

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
LR = {"a5": "3e-4", "a6": "3e-4", "a7": "3e-4", "s7": "1e-3"}
FRESH = 999
LENS = (2048, 131072)


def internal_selection(log, rule):
    """The internal method's choice from its logged grid, under the K1b or the relative rule."""
    from tools.robust_extract import RELATIVE, THRESH
    ok = [e for e in log if e["status"] == "ok"]
    if rule == "k1b":
        cs = [e for e in ok if e["agree"] >= THRESH]
    else:
        best = max((e["agree"] for e in ok), default=None)
        cs = [e for e in ok if best is not None and e["agree"] >= best - RELATIVE]
    return min(cs, key=lambda e: e["K"]) if cs else None


def recover_at(model, orbit, n_tok, dev, tol):
    """scale_pipeline.automatic_repair's recovery, verification and table construction, at a given tolerance."""
    from tools.compile_control import token_operators
    from tools.scale_pipeline import KMAX, latin_checks, multiply_fast, recover_fast, verify_fast
    Q, _, _ = token_operators(model, orbit, n_tok, dev)
    Q = Q.cpu()
    s0 = orbit.start.detach().double().cpu()
    s0 = s0 / s0.norm()
    got = recover_fast(Q, s0, tol, KMAX)
    if got is None:
        return Q, s0, None, None, {"recovered": False}, None
    _, table, words = got
    v = verify_fast(table, 0)
    if not (v.get("tokens_are_permutations") and v.get("regular") and v.get("transitive")):
        return Q, s0, table, words, v, None
    mult = multiply_fast(table, words)
    v.update(latin_checks(mult, 0))
    return Q, s0, table, words, v, (mult if v["latin_square"] and v["identity_is_start"] else None)


def repair_from(Q, s0, table, words, mult, n_tok):
    """scale_pipeline.automatic_repair's repair step."""
    from tools.compile_compact import krylov
    from tools.oracle_repair import near_rep
    from tools.repair_split import lift
    from tools.scale_pipeline import kazhdan_chunked
    U = krylov(Q, s0)
    Qw = torch.stack([U.T @ Q[a] @ U for a in range(Q.shape[0])])
    rho, _, _ = kazhdan_chunked(near_rep(Qw, dict(enumerate(words))), mult)
    return torch.stack([lift(U, rho[int(table[a, 0])]) for a in range(n_tok)])


def internal_structure(table, words, T, s0):
    from tools.synthetic_teachers import true_states
    L = max(1, max(len(w) for w in words))
    X = np.zeros((len(words), L), dtype=np.int64)
    for i, w in enumerate(words):
        X[i, :len(w)] = w
    st = true_states(T, s0, X)
    m = np.array([st[i, len(w) - 1] if w else s0 for i, w in enumerate(words)])
    tb = table.numpy()
    return {"bijective": bool(len(words) == T.shape[1] and len(set(m.tolist())) == T.shape[1]),
            "transitions_correct": float((m[tb] == T[:, m]).mean()), "start_correct": bool(m[0] == s0)}


def score(pred, Y, ref):
    err = pred != Y
    return {"errors": int(err.sum()), "tail_errors": int(err[:, -64:].sum()), "positions": int(err.size),
            "tail_positions": int(err[:, -64:].size), "agree_teacher": float((pred == ref).mean())}


def main():
    from tools.compile_control import SHORT
    from tools.compile_select import WITNESS_N, WITNESS_SEED
    from tools.oracle_repair import RepairedTransport
    from tools.robust_extract import ModelTeacher, extract, run_automaton, structure
    from tools.scale_pipeline import Stage, build_model_for, predict
    from tools.synthetic_teachers import group_automaton
    from zoology.data.word_problems import build_group, build_word_problem
    from zoology.mixers.tally_orbit import OrbitField
    group, seed = sys.argv[1], int(sys.argv[2])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = ROOT / "checkpoints" / f"orbit-gdp-{group}-lr{LR[group]}-s{seed}.pt"
    model, vocab = build_model_for(group, dev)
    model.load_state_dict(torch.load(ckpt, map_location=dev), strict=True)
    orbit = [m for _, m in model.named_modules() if isinstance(m, OrbitField)][0]
    n_tok = len(build_group(group)[1]) + 1
    T, s0 = group_automaton(group)
    scale = json.loads((ROOT / "results" / f"SCALE-{group}-orbit-gdp-s{seed}.json").read_text())
    teacher = ModelTeacher(model, dev)
    W = torch.randint(0, n_tok, (WITNESS_N, SHORT), generator=torch.Generator().manual_seed(WITNESS_SEED)).numpy()
    ref = teacher.predict(W)
    fresh = {L: build_word_problem(group=group, vocab_size=vocab, num_examples=64 if L <= 32768 else 16,
                                   input_seq_len=L, seed=seed + FRESH) for L in LENS}
    X = {L: fresh[L].inputs.numpy() for L in LENS}
    Y = {L: fresh[L].labels.numpy() for L in LENS}
    tref = {L: teacher.predict(X[L]) for L in LENS}
    rec = {"group": group, "seed": seed, "order": int(T.shape[1]), "teacher": {}, "arms": {}}
    for L in LENS:
        rec["teacher"][str(L)] = score(tref[L], Y[L], tref[L])
    ck_bytes = ckpt.stat().st_size
    print(f"\n### compare  {ckpt.name}  group {group} ({T.shape[1]} states)  seed {seed}")
    print(f"  teacher      L2048 errors {rec['teacher']['2048']['errors']:>7d}   "
          f"L131072 errors {rec['teacher']['131072']['errors']:>7d}")

    # Internal methods
    st = scale.get("stages", {})
    wall = sum(st[k]["wall_s"] for k in ("operators", "control_extraction", "verification", "table_construction", "repair")
               if k in st)
    n_ok = sum(e["status"] == "ok" for e in scale.get("extraction_log", []))
    tokens = 32 * SHORT + WITNESS_N * SHORT * (1 + n_ok)          # operator probe, witness reference, one run per ok table
    for rule in ("k1b", "relative"):
        sel = internal_selection(scale.get("extraction_log", []), rule)
        arm = {"rule": rule, "tokens": tokens, "wall_s": wall, "reads_weights": True}
        if sel is None:
            arm.update(status="no table selected")
        else:
            cache = ROOT / "checkpoints" / f"orbit-gdp-{group}-lr{LR[group]}-s{seed}-qauto.pt"
            same = scale.get("tol") is not None and abs(sel["tol"] - scale["tol"]) < 1e-15
            t0 = time.perf_counter()
            Qop, s0v, table, words, v, mult = recover_at(model, orbit, n_tok, dev, sel["tol"])
            Q = None
            if mult is not None:
                Q = torch.load(cache) if same and cache.exists() else repair_from(Qop, s0v, table, words, mult, n_tok)
            if not same:
                arm["wall_s"] = wall + time.perf_counter() - t0          # the relative rule's own recovery and repair
            arm.update(tol=sel["tol"], K=None if table is None else int(table.shape[1]), verification=v)
            if table is not None:
                arm["structure"] = internal_structure(table, words, T, s0)
            if Q is None:
                arm.update(status="failed verification")
            else:
                arm.update(status="ok", storage_bytes=ck_bytes + Q.numel() * 4)
                patch = RepairedTransport(orbit, Q, torch.float32)
                patch.install()
                try:
                    for L in LENS:
                        t1, preds = time.perf_counter(), []
                        with torch.no_grad():
                            for i in range(len(X[L])):
                                x = torch.from_numpy(X[L][i:i + 1]).to(dev)
                                patch.ids = x
                                preds.append(predict(model, x).cpu().numpy())
                        arm[str(L)] = score(np.concatenate(preds), Y[L], tref[L])
                        arm[str(L)]["inference_s_per_seq"] = (time.perf_counter() - t1) / len(X[L])
                finally:
                    patch.remove()
        rec["arms"][f"internal_{rule}"] = arm

    # Black box methods
    for name, faithful in (("robust", False), ("faithful", True)):
        prof = {}
        with Stage("extract", prof):
            print(f"  -- {name} arm", flush=True)
            r = extract(teacher, n_tok, W, ref, faithful=faithful, dev=dev, verbose=True)
        cands = [{k: c.get(k) for k in ("rho", "K", "status", "consistency", "missing", "agree")} for c in r["candidates"]]
        for rule in ("primary", "secondary"):
            sel = r[rule]
            arm = {"rule": "k1b" if rule == "primary" else "relative", "tokens": r["tokens"], "rows": r["rows"],
                   "wall_s": prof["extract"]["wall_s"], "peak_rss_mb": prof["extract"]["peak_rss_mb"],
                   "peak_cuda_mb": prof["extract"]["peak_cuda_mb"], "candidates": cands, "reads_weights": False}
            if sel is None:
                arm.update(status="no table selected")
            else:
                arm.update(status="ok", rho=sel["rho"], K=sel["K"], consistency=sel["consistency"],
                           missing=sel["missing"], agree_witness=sel["agree"],
                           structure=structure(sel, r["table"], T, s0),
                           storage_bytes=int(sel["delta"].size + sel["out"].size) * 4)
                for L in LENS:
                    t1 = time.perf_counter()
                    pred = run_automaton(sel["delta"], sel["out"], sel["j0"], X[L])
                    arm[str(L)] = score(pred, Y[L], tref[L])
                    arm[str(L)]["inference_s_per_seq"] = (time.perf_counter() - t1) / len(X[L])
            rec["arms"][f"{name}_{arm['rule']}"] = arm

    for k, a in rec["arms"].items():
        if a["status"] != "ok":
            print(f"  {k:<18} {a['status']}   tokens {a['tokens'] / 1e6:.2f}M  {a['wall_s']:.0f}s")
            continue
        s = a["structure"]
        print(f"  {k:<18} K {a['K']:>5}  bijective {s['bijective']}  transitions {s['transitions_correct']:.4f}"
              f"   L2048 err {a['2048']['errors']:>6d}   L131072 err {a['131072']['errors']:>7d} "
              f"(tail {a['131072']['tail_errors']})  agree-teacher@2048 {a['2048']['agree_teacher']:.4f}"
              f"   tokens {a['tokens'] / 1e6:.2f}M  {a['wall_s']:.0f}s  storage {a['storage_bytes']:,} B")
    out = ROOT / "results" / f"COMPARE-{group}-orbit-gdp-s{seed}.json"
    out.write_text(json.dumps(rec, indent=2, default=float))
    print(f"  wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
