"""Scalable automatic repair with per stage profiling.

Same mathematics as tools/auto_repair.py; only avoidable memory is removed. Each fast component must
reproduce the original on the three A5 checkpoints before it is used on
anything larger.

  recover_fast        preallocated representatives instead of re-stacking a Python list every step
  select_fast         the K1b witness-selection rule on recover_fast, with an explicit state budget
  verify_fast         permutations as numpy rows; group closure keyed by row bytes
  multiply_fast       mult[k] obtained by running word k on ALL states at once
  hom_defect_chunked  the maximum over (g, h), in blocks of g
  kazhdan_chunked     the group average, formed block by block over h
  predict             argmax through the model's own lm_head in position chunks (no L x vocab tensor)
  Stage               per-stage wall time, peak process RSS (VmHWM, reset per stage) and peak CUDA memory

Usage:  python tools/scale_pipeline.py <checkpoint.pt> <group> <seed> [kmax]
"""
import collections, itertools, json, math, pathlib, sys, time

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

KMAX = 8192
LENS = (128, 2048, 131072)


# Profiling
def _status(key):
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith(key):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return float("nan")


class Stage:
    """Wall time, peak RSS during the stage (VmHWM after a per-stage reset), and peak CUDA memory."""

    def __init__(self, name, log):
        self.name, self.log = name, log

    def __enter__(self):
        try:
            with open("/proc/self/clear_refs", "w") as f:
                f.write("5")
            self.reset = True
        except OSError:
            self.reset = False
        self.rss0 = _status("VmRSS:")
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        self.t = time.perf_counter()
        return self

    def __exit__(self, *exc):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.log[self.name] = {
            "wall_s": time.perf_counter() - self.t, "rss_start_mb": self.rss0,
            "peak_rss_mb": _status("VmHWM:"), "hwm_reset": self.reset,
            "peak_cuda_mb": torch.cuda.max_memory_allocated() / 2 ** 20 if torch.cuda.is_available() else 0.0}
        return False


# Recovery
def recover_fast(Q, start, tol, kmax=KMAX):
    """tools.compile_control.recover with a preallocated representative array; identical arithmetic."""
    n_act, d = Q.shape[0], Q.shape[1]
    reps = torch.empty(kmax, d, dtype=start.dtype)
    reps[0] = start
    n, words = 1, [()]
    table = torch.full((n_act, kmax), -1, dtype=torch.long)
    frontier = [0]
    while frontier:
        nxt = []
        for j in frontier:
            for a in range(n_act):
                s = Q[a] @ reps[j]
                dist = (reps[:n] - s).norm(dim=1)
                k = int(dist.argmin())
                if float(dist[k]) < tol:
                    table[a, j] = k
                    continue
                if n >= kmax:
                    return None
                reps[n] = s
                words.append(words[j] + (a,))
                table[a, j] = n
                nxt.append(n)
                n += 1
        frontier = nxt
    return reps[:n].clone(), table[:, :n].clone(), words


def select_fast(Q, start, witness, kmax=KMAX, grid=None):
    """tools.compile_select.select on recover_fast: smallest consistent table passing the witness."""
    from tools.compile_control import consistency
    from tools.compile_select import GRID, THRESH
    grid = GRID if grid is None else grid
    best, log = None, []
    for tol in grid:
        got = recover_fast(Q, start, float(tol), kmax)
        if got is None:
            log.append({"tol": float(tol), "K": None, "status": "over budget"})
            continue
        reps, table, words = got
        eta, dmin = consistency(Q, reps, table)
        if not eta < dmin / 2:
            log.append({"tol": float(tol), "K": int(reps.shape[0]), "status": "inconsistent"})
            continue
        agree = witness(reps, table)
        log.append({"tol": float(tol), "K": int(reps.shape[0]), "status": "ok", "agree": agree})
        if agree >= THRESH and (best is None or reps.shape[0] < best[1].shape[0]):
            best = (float(tol), reps, table, words)
    return best, log


# Verification and tables
def verify_fast(table, j0=0, cap_factor=1):
    """The verification report of tools.auto_repair.verify_and_multiply, with a memory-safe cap.

    The closure only has to decide regularity -- a regular action's group has exactly K elements --
    so cap_factor=1 suffices and keeps memory near K^2 int32 entries. The original's 50 x K would
    hold ~10 GB of permutations on a non-regular table at K = 5040. A group larger than the cap is
    reported as "> cap", as the original reports it.
    """
    A, K = table.shape
    T = table.numpy().astype(np.int32)
    ident = np.arange(K, dtype=np.int32)
    rep = {"K": K, "tokens_are_permutations": all(np.array_equal(np.sort(T[a]), ident) for a in range(A))}
    if not rep["tokens_are_permutations"]:
        return rep
    rep["identity_tokens"] = [a for a in range(A) if np.array_equal(T[a], ident)]
    seen, frontier, cap = {ident.tobytes()}, [ident], cap_factor * K
    while frontier and len(seen) <= cap:
        nxt = []
        for g in frontier:
            for a in range(A):
                h = T[a][g]
                key = h.tobytes()
                if key not in seen:
                    seen.add(key)
                    nxt.append(h)
            if len(seen) > cap:
                break
        frontier = nxt
    rep["group_order"] = len(seen) if len(seen) <= cap else f"> {cap}"
    rep["regular"] = len(seen) == K
    reach, front = {j0}, [j0]
    while front:
        nxt = []
        for j in front:
            for a in range(A):
                k = int(T[a][j])
                if k not in reach:
                    reach.add(k)
                    nxt.append(k)
        front = nxt
    rep["transitive"] = len(reach) == K
    return rep


def multiply_fast(table, words):
    """mult[k][l] = state reached by running word k from l -- all l at once."""
    T = table.numpy()
    K = T.shape[1]
    mult = np.empty((K, K), dtype=np.int64)
    base = np.arange(K)
    for k, w in enumerate(words):
        cur = base.copy()
        for a in w:
            cur = T[a][cur]
        mult[k] = cur
    return torch.from_numpy(mult)


def latin_checks(mult, j0=0):
    K = mult.shape[0]
    m = mult.numpy()
    r = np.arange(K)
    latin = bool((np.sort(m, axis=1) == r).all() and (np.sort(m, axis=0) == r[:, None]).all())
    ident = bool((m[j0] == r).all() and (m[:, j0] == r).all())
    return {"latin_square": latin, "identity_is_start": ident}


# Repair
def hom_defect_chunked(rho, mult, block=64):
    K, worst = rho.shape[0], 0.0
    for g0 in range(0, K, block):
        g = slice(g0, min(g0 + block, K))
        prod = torch.einsum("gij,hjk->ghik", rho[g], rho)
        worst = max(worst, float(torch.linalg.matrix_norm(prod - rho[mult[g]], ord=2).max()))
    return worst


def kazhdan_chunked(rho, mult, iters=200, tol=1e-13, block=64):
    K = rho.shape[0]
    d = hom_defect_chunked(rho, mult, block)
    for it in range(iters):
        if d < tol:
            return rho, it, d
        avg = torch.empty_like(rho)
        for h0 in range(0, K, block):
            h = slice(h0, min(h0 + block, K))
            avg[h] = torch.einsum("gji,ghjk->hik", rho, rho[mult[:, h]]) / K
        U, _, Vh = torch.linalg.svd(avg)
        rho = U @ Vh
        d = hom_defect_chunked(rho, mult, block)
    return rho, iters, d


# Model helpers
def build_model_for(group, device):
    """The configuration tools/unbounded.py trains, for any group."""
    from zoology.config import ModelConfig
    from zoology.data.word_problems import build_group
    from zoology.experiments.architectures import ARCHITECTURES
    from zoology.experiments import iclr_protocol as P
    from zoology.model import LanguageModel
    order = len(build_group(group)[2])
    vocab = 1 << (max(order, 16) - 1).bit_length()
    cfg = ModelConfig(block_type="TransformerBlock", vocab_size=vocab, d_model=P.D_MODEL,
                      n_layers=P.N_LAYERS, sequence_mixer=ARCHITECTURES["orbit-gdp"](P.D_MODEL),
                      max_position_embeddings=0, name="orbit-gdp")
    return LanguageModel(cfg).to(device).eval(), vocab


def predict(model, x, chunk=4096):
    """argmax of the model's own logits, with lm_head applied in position chunks."""
    bb, head = getattr(model, "backbone", None), getattr(model, "lm_head", None)
    if bb is None or head is None:
        return model(x).argmax(-1)
    h = bb(x)
    return torch.cat([head(h[:, s:s + chunk]).argmax(-1) for s in range(0, h.shape[1], chunk)], dim=1)


def evaluate_group(model, group, L, seed, vocab, device, comp=None, automaton=None):
    from zoology.data.word_problems import build_word_problem
    from tools.compile_control import map_sequential
    n_ex = 64 if L <= 32768 else (16 if L <= 262144 else 8)
    pr = build_word_problem(group=group, vocab_size=vocab, num_examples=n_ex, input_seq_len=L, seed=seed + 555)
    hit, perfect = torch.zeros(L), 0
    step = 8 if L <= 8192 else 1
    with torch.no_grad():
        for i in range(0, n_ex, step):
            xb, yb = pr.inputs[i:i + step], pr.labels[i:i + step]
            if automaton is not None:
                table, out = automaton
                pred = torch.from_numpy(out[map_sequential(table, xb.numpy(), 0)])
            else:
                xg = xb.to(device)
                if comp is not None:
                    comp.ids = xg
                pred = predict(model, xg).cpu()
            ok = pred == yb
            hit += ok.float().sum(0)
            perfect += int(ok[:, -64:].all(dim=1).sum())
    a = hit / n_ex
    return float(a.mean()), float(a[-64:].mean()), perfect, n_ex


def blackbox_scaled(model, n_tokens, device, kmax=KMAX, depth=2, batch=512):
    """tools.compile_control.blackbox_extract, batched and reading only the last position's logits."""
    suffixes = [u for l in range(1, depth + 1) for u in itertools.product(range(n_tokens), repeat=l)]
    bb, head = getattr(model, "backbone", None), getattr(model, "lm_head", None)

    def last_labels(words):
        res = [None] * len(words)
        by_len = collections.defaultdict(list)
        for i, w in enumerate(words):
            by_len[len(w)].append(i)
        with torch.no_grad():
            for _, idx in by_len.items():
                for s in range(0, len(idx), batch):
                    part = idx[s:s + batch]
                    x = torch.tensor([words[i] for i in part], device=device)
                    lab = (head(bb(x)[:, -1]) if bb is not None else model(x)[:, -1]).argmax(-1).tolist()
                    for i, p in zip(part, lab):
                        res[i] = p
        return res

    def sigs(ws):
        lab = last_labels([w + u for w in ws for u in suffixes])
        n = len(suffixes)
        return [tuple(lab[i * n:(i + 1) * n]) for i in range(len(ws))]

    index = {sigs([()])[0]: 0}
    words, out, table = [()], [None], {}
    frontier = [0]
    while frontier:
        cand = [(j, a, words[j] + (a,)) for j in frontier for a in range(n_tokens)]
        cs, labs = sigs([w for _, _, w in cand]), last_labels([w for _, _, w in cand])
        nxt = []
        for (j, a, w), s, lab in zip(cand, cs, labs):
            if s not in index:
                if len(words) >= kmax:
                    return None
                index[s] = len(words)
                words.append(w)
                out.append(None)
                nxt.append(index[s])
            k = index[s]
            table[(a, j)] = k
            if out[k] is None:
                out[k] = lab
        frontier = nxt
    t = np.empty((n_tokens, len(words)), dtype=np.int64)
    for (a, j), k in table.items():
        t[a, j] = k
    return t, np.array([-1 if o is None else o for o in out], dtype=np.int64)


def automatic_repair(model, orbit, n_tok, device, kmax, stages):
    """The full no-group-table pipeline. Returns (Qauto, record) or (None, record)."""
    from tools.compile_control import Compiled, SHORT, token_operators
    from tools.compile_compact import krylov
    from tools.compile_select import WITNESS_N, WITNESS_SEED
    from tools.oracle_repair import near_rep
    from tools.repair_split import lift
    rec = {}
    with Stage("operators", stages):
        Q, _, _ = token_operators(model, orbit, n_tok, device)
        Q = Q.cpu()
        s0 = orbit.start.detach().double().cpu()
        s0 = s0 / s0.norm()
    x = torch.randint(0, n_tok, (WITNESS_N, SHORT), generator=torch.Generator().manual_seed(WITNESS_SEED)).to(device)
    with torch.no_grad():
        ref = torch.cat([predict(model, x[i:i + 32]) for i in range(0, WITNESS_N, 32)])

    def witness(reps, table):
        with torch.no_grad():
            comp = Compiled(orbit, table.to(device), orbit.read(orbit.state_norm(reps.float().to(device))), 0)
            comp.install()
            outs = []
            try:
                for i in range(0, WITNESS_N, 32):
                    comp.ids = x[i:i + 32]
                    outs.append(predict(model, x[i:i + 32]))
            finally:
                comp.remove()
        return float((torch.cat(outs) == ref).float().mean())

    with Stage("control_extraction", stages):
        best, xlog = select_fast(Q, s0, witness, kmax)
    rec["extraction_log"] = xlog
    if best is None:
        rec["stage_failed"] = "extraction"
        return None, rec
    tol, reps, table, words = best
    rec.update(tol=tol, K=int(table.shape[1]))
    with Stage("verification", stages):
        vrep = verify_fast(table, 0)
    rec["verification"] = vrep
    if not (vrep.get("tokens_are_permutations") and vrep.get("regular") and vrep.get("transitive")):
        rec["stage_failed"] = "verification"
        return None, rec
    with Stage("table_construction", stages):
        mult = multiply_fast(table, words)
        vrep.update(latin_checks(mult, 0))
    if not (vrep["latin_square"] and vrep["identity_is_start"]):
        rec["stage_failed"] = "table"
        return None, rec
    with Stage("repair", stages):
        U = krylov(Q, s0)
        Qw = torch.stack([U.T @ Q[a] @ U for a in range(Q.shape[0])])
        rho0 = near_rep(Qw, dict(enumerate(words)))
        d0 = hom_defect_chunked(rho0, mult)
        rho, iters, d1 = kazhdan_chunked(rho0, mult)
        elem = [int(table[a, 0]) for a in range(Q.shape[0])]
        Qauto = torch.stack([lift(U, rho[e]) for e in elem])
    rec.update(r=int(U.shape[1]), hom_defect_learned=d0, hom_defect_exact=d1, iterations=iters, token_elements=elem)
    return Qauto, rec


def main():
    from tools.oracle_repair import RepairedTransport
    from zoology.data.word_problems import build_group
    from zoology.mixers.tally_orbit import OrbitField
    ckpt, group, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    kmax = int(sys.argv[4]) if len(sys.argv) > 4 else KMAX
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    stages, rec = {}, {"checkpoint": ckpt, "group": group, "seed": seed, "kmax": kmax}
    model, vocab = build_model_for(group, dev)
    model.load_state_dict(torch.load(ckpt, map_location=dev), strict=True)
    orbit = [m for _, m in model.named_modules() if isinstance(m, OrbitField)][0]
    n_tok = len(build_group(group)[1]) + 1                 # input alphabet, from the task's token format
    print(f"\n### scale  {ckpt}  group {group}  seed {seed}  budget {kmax}")
    for L in (128, 131072):
        with Stage(f"eval_O_L{L}", stages):
            rec[f"O{L}"] = evaluate_group(model, group, L, seed, vocab, dev)
    print(f"  original   L128 tail {rec['O128'][1]:.4f}   L131072 tail {rec['O131072'][1]:.4f}")
    Qauto, arec = automatic_repair(model, orbit, n_tok, dev, kmax, stages)
    rec.update(arec)
    if Qauto is None:
        print(f"  STOP at {arec['stage_failed']}")
    else:
        print(f"  extracted K={arec['K']} (true order {len(build_group(group)[2])}, diagnostic)  "
              f"r={arec['r']}  defect {arec['hom_defect_learned']:.4f} -> {arec['hom_defect_exact']:.1e}  "
              f"identity tokens {arec['verification'].get('identity_tokens')}")
        patch = RepairedTransport(orbit, Qauto, torch.float32)
        patch.install()
        for L in LENS:
            with Stage(f"eval_repair_L{L}", stages):
                rec[f"A{L}"] = evaluate_group(model, group, L, seed, vocab, dev, comp=patch)
            a, t, k, n = rec[f"A{L}"]
            print(f"  repaired   L{L:<7d} acc {a:.4f}  tail {t:.4f}   {k}/{n} seq perfect")
        patch.remove()
    with Stage("blackbox_extraction", stages):
        auto = blackbox_scaled(model, n_tok, dev, kmax)
    if auto is None:
        rec["blackbox"] = "over budget"
        print("  black-box: over budget")
    else:
        rec["blackbox_K"] = int(auto[0].shape[1])
        rec["blackbox_bytes"] = int(auto[0].nbytes + auto[1].nbytes)
        for L in LENS:
            with Stage(f"eval_blackbox_L{L}", stages):
                rec[f"E{L}"] = evaluate_group(model, group, L, seed, vocab, dev, automaton=auto)
        print(f"  black-box  K={rec['blackbox_K']}  L131072 tail {rec['E131072'][1]:.4f}")
    rec["stages"] = stages
    for k, v in stages.items():
        print(f"  [{k:<22}] {v['wall_s']:>8.2f}s   peak RSS {v['peak_rss_mb']:>8.0f} MB (start {v['rss_start_mb']:.0f})"
              f"   peak CUDA {v['peak_cuda_mb']:>7.0f} MB")
    out = ROOT / "results" / f"SCALE-{group}-orbit-gdp-s{seed}.json"
    out.write_text(json.dumps(rec, indent=2, default=float))
    print(f"\n  wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
