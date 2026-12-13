"""Compile the learned control quotient of a trained model's first transport layer.

An orbit model may already contain correct finite control semantics at short lengths, implemented by a
continuously drifting product of float matrices. This recovers that finite process from the
model's learned operators and short data only, executes it exactly by integer lookup,
renders each class through the model's own frozen interface Phi(s) = read(state_norm(s)), and
leaves every other weight -- both inner memories, the second layer, the decoder -- untouched.

Given: the checkpoint, token inputs, trajectories of length <= 128.
Not given: the group's multiplication table, what tokens mean, target states, any label at
length > 128. Tolerances are frozen from short data before anything long is evaluated.

Arms:  O original.  C layer-0 transport compiled, all else frozen.  E black-box automaton
extraction from input/output behaviour on the same short words, run standalone.

Usage:  python tools/compile_control.py <checkpoint.pt> <seed> [L1,L2,...]
"""
import collections, itertools, json, math, pathlib, sys, time

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

GROUP = "a5"
KMAX = 128
SHORT = 128


# Exact finite execution
def map_prefix_scan(delta: torch.Tensor, tokens: torch.Tensor, j0: int) -> torch.Tensor:
    """Class index after every token, by log-depth composition of finite maps.

    delta[a] is a map {0..K-1} -> {0..K-1}. The prefix F_t = f_t o ... o f_1 is formed by
    doubling, and (f o g)[k] = f[g[k]] is a gather. No floating-point value is ever carried
    from one position to the next, so there is nothing to accumulate error.
    """
    b, n = tokens.shape
    k = delta.shape[1]
    maps = delta[tokens]                                                   # (b, n, k)
    ident = torch.arange(k, device=delta.device).view(1, 1, k).expand(b, n, k)
    shift = 1
    while shift < n:
        earlier = torch.cat([ident[:, :shift], maps[:, :-shift]], dim=1)
        maps = torch.gather(maps, 2, earlier)
        shift *= 2
    return maps[..., j0]


def map_sequential(delta: np.ndarray, tokens: np.ndarray, j0: int) -> np.ndarray:
    """The same trajectory one step at a time; exists only to verify map_prefix_scan."""
    b, n = tokens.shape
    out = np.empty((b, n), dtype=np.int64)
    j = np.full(b, j0, dtype=np.int64)
    for t in range(n):
        j = delta[tokens[:, t], j]
        out[:, t] = j
    return out


# Recovery
def gap_tolerance(states: torch.Tensor, sample: int = 3000, seed: int = 0):
    """Merge threshold from the widest multiplicative gap below the median pairwise distance.

    For a finite action, distances are ~0 within a class and >= the class separation between
    classes, and between-class pairs dominate, so the within/between gap sits below the median.
    Returns (tol, lo, hi) where tol is the geometric midpoint of the gap [lo, hi].
    """
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(states.shape[0], generator=g)[:sample]
    s = states[idx].double().cpu()
    d = torch.cdist(s, s).flatten()
    d = d[d > 1e-12].sort().values
    med = float(d[len(d) // 2])
    d = d[d <= med]
    logd = d.log()
    i = int((logd[1:] - logd[:-1]).argmax())
    lo, hi = float(d[i]), float(d[i + 1])
    return math.sqrt(lo * hi), lo, hi


def recover(Q: torch.Tensor, start: torch.Tensor, tol: float, kmax: int = KMAX):
    """Breadth-first closure of `start` under the learned operators, merging within `tol`.

    Returns (reps, table, words), or None if more than `kmax` classes are needed. BFS order
    makes every representative the state after a SHORTEST word reaching its class.
    """
    n_act = Q.shape[0]
    reps, words, delta = [start], [()], {}
    frontier = [0]
    while frontier:
        nxt = []
        for j in frontier:
            for a in range(n_act):
                s = Q[a] @ reps[j]
                dist = (torch.stack(reps) - s).norm(dim=1)
                k = int(dist.argmin())
                if float(dist[k]) < tol:
                    delta[(a, j)] = k
                    continue
                if len(reps) >= kmax:
                    return None
                reps.append(s)
                words.append(words[j] + (a,))
                delta[(a, j)] = len(reps) - 1
                nxt.append(len(reps) - 1)
        frontier = nxt
    table = torch.empty(n_act, len(reps), dtype=torch.long)
    for (a, j), k in delta.items():
        table[a, j] = k
    return torch.stack(reps), table, words


def consistency(Q: torch.Tensor, reps: torch.Tensor, table: torch.Tensor):
    """eta = worst one-step error of the table; Delta = closest pair of representatives.

    eta < Delta/2 makes nearest-representative successors unambiguous AT the representatives.
    It does not make neighbourhoods invariant and it does not certify target semantics.
    """
    img = torch.einsum("aij,kj->aki", Q, reps)                              # Q_a c_j
    eta = float((img - reps[table]).norm(dim=-1).max())
    d = torch.cdist(reps, reps)
    d.fill_diagonal_(float("inf"))
    return eta, float(d.min())


def moore(table: torch.Tensor, outputs: torch.Tensor, otol: float = 1e-4) -> int:
    """Size of the coarsest partition consistent with rendered outputs and transitions."""
    k = table.shape[1]
    block, seen = [], []
    for j in range(k):
        for b, o in enumerate(seen):
            if float((outputs[j] - o).abs().max()) < otol:
                block.append(b)
                break
        else:
            block.append(len(seen))
            seen.append(outputs[j])
    while True:
        sig = {}
        new = [sig.setdefault((block[j],) + tuple(block[int(table[a, j])]
                              for a in range(table.shape[0])), len(sig)) for j in range(k)]
        if len(set(new)) == len(set(block)):
            return len(set(new))
        block = new


# Compiled executor
class Compiled:
    """Replaces a transport layer's forward: j_t by integer scan, z_t by table lookup.

    The inner memory is called exactly as before, on hidden + z_t, so everything downstream of
    the transport sees the same interface it was trained on -- only its source changes.
    """

    def __init__(self, orbit, table: torch.Tensor, V: torch.Tensor, j0: int = 0):
        self.orbit, self.table, self.V, self.j0 = orbit, table, V, j0
        self.ids = None
        self._orig = orbit.forward

    def forward(self, hidden, *args, **kwargs):
        if self.ids is None or self.ids.shape[:2] != hidden.shape[:2]:
            raise RuntimeError("Compiled executor needs the current token ids (set .ids)")
        j = map_prefix_scan(self.table, self.ids, self.j0)
        return self.orbit.inner(hidden + self.V[j].to(hidden.dtype), *args, **kwargs)

    def install(self):
        self.orbit.forward = self.forward

    def remove(self):
        self.orbit.forward = self._orig


# Black box comparator
def blackbox_extract(model, n_tokens: int, device, kmax: int = KMAX, depth: int = 2):
    """Moore-style automaton extraction from input/output behaviour on short words only.

    A prefix's class is its signature: the model's predicted label after the prefix followed by
    each suffix of length 1..depth. Labels are discrete, so there is no tolerance to choose.
    Returns (table, out) or None over budget. out[j] is the label read in class j.
    """
    suffixes = [u for l in range(1, depth + 1) for u in itertools.product(range(n_tokens), repeat=l)]

    def last_labels(words):
        res = [None] * len(words)
        by_len = collections.defaultdict(list)
        for i, w in enumerate(words):
            by_len[len(w)].append(i)
        with torch.no_grad():
            for _, idx in by_len.items():
                x = torch.tensor([words[i] for i in idx], device=device)
                for i, p in zip(idx, model(x)[:, -1].argmax(-1).tolist()):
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
    t = torch.empty(n_tokens, len(words), dtype=torch.long)
    for (a, j), k in table.items():
        t[a, j] = k
    return t, torch.tensor([-1 if o is None else o for o in out], dtype=torch.long)


# Model helpers
def build_model(device):
    from zoology.config import ModelConfig
    from zoology.data.word_problems import build_group
    from zoology.experiments.architectures import ARCHITECTURES
    from zoology.experiments import iclr_protocol as P
    from zoology.model import LanguageModel
    order = len(build_group(GROUP)[2])
    vocab = 1 << (max(order, 16) - 1).bit_length()
    cfg = ModelConfig(block_type="TransformerBlock", vocab_size=vocab, d_model=P.D_MODEL,
                      n_layers=P.N_LAYERS, sequence_mixer=ARCHITECTURES["orbit-gdp"](P.D_MODEL),
                      max_position_embeddings=0, name="orbit-gdp")
    return LanguageModel(cfg).to(device).eval(), vocab


def token_operators(model, orbit, n_tokens, device):
    """Q_a exactly as the layer-0 transport computes it, plus a token-constancy check."""
    from zoology.mixers.tally_orbit import householder_pair
    got = {}
    h = orbit.register_forward_pre_hook(lambda m, a: got.__setitem__("h", a[0].detach()))
    x = torch.randint(0, n_tokens, (32, SHORT), generator=torch.Generator().manual_seed(1)).to(device)
    with torch.no_grad():
        model(x)
    h.remove()
    states = orbit.last_state.reshape(-1, orbit.dim).detach()
    with torch.no_grad():
        raw = orbit.operator_head(orbit.input_norm(got["h"])).float().double()
        u, v = raw.chunk(2, dim=-1)
        q_all = householder_pair(u, v, beta=orbit.beta)
    Q, spread = [], 0.0
    for a in range(n_tokens):
        qa = q_all[x == a]
        spread = max(spread, float((qa - qa[0]).abs().max()))
        Q.append(qa[0])
    return torch.stack(Q), spread, states


def evaluate(model, L, seed, vocab, device, comp=None, automaton=None):
    from zoology.data.word_problems import build_word_problem
    n_ex = 64 if L <= 32768 else (16 if L <= 262144 else 8)
    pr = build_word_problem(group=GROUP, vocab_size=vocab, num_examples=n_ex, input_seq_len=L,
                            seed=seed + 555)
    hit = torch.zeros(L, device=device)
    step = 8 if L <= 8192 else 1
    with torch.no_grad():
        for i in range(0, n_ex, step):
            xb, yb = pr.inputs[i:i + step].to(device), pr.labels[i:i + step].to(device)
            if automaton is not None:
                table, out = automaton
                pred = out[map_prefix_scan(table, xb, 0)]
            else:
                if comp is not None:
                    comp.ids = xb
                pred = model(xb).argmax(-1)
            hit += (pred == yb).float().sum(0)
    a = hit / n_ex
    tail = float(a[-64:].mean())
    return float(a.mean()), tail, 1.96 * math.sqrt(max(tail * (1 - tail), 1e-12) / (64 * n_ex))


def evaluate_seq(model, L, seed, vocab, device, comp=None):
    """evaluate() on the same data, plus the number of SEQUENCES whose last-64 window is perfect.

    Tokens within a sequence are correlated, so evaluate()'s token-level binomial interval treats
    dependent outcomes as independent and collapses to zero width at 1.0. The defensible statement
    at long length is "k of n sequences perfect in their tail", with the zero-failure 95% upper
    bound 1 - 0.05**(1/n) on the per-sequence failure rate.
    """
    from zoology.data.word_problems import build_word_problem
    n_ex = 64 if L <= 32768 else (16 if L <= 262144 else 8)
    pr = build_word_problem(group=GROUP, vocab_size=vocab, num_examples=n_ex, input_seq_len=L,
                            seed=seed + 555)
    hit, perfect = torch.zeros(L, device=device), 0
    step = 8 if L <= 8192 else 1
    with torch.no_grad():
        for i in range(0, n_ex, step):
            xb, yb = pr.inputs[i:i + step].to(device), pr.labels[i:i + step].to(device)
            if comp is not None:
                comp.ids = xb
            ok = model(xb).argmax(-1) == yb
            hit += ok.float().sum(0)
            perfect += int(ok[:, -64:].all(dim=1).sum())
    a = hit / n_ex
    return (float(a.mean()), float(a[-64:].mean()), perfect, n_ex,
            (1 - 0.05 ** (1 / n_ex)) if perfect == n_ex else None)


def main():
    from zoology.data.word_problems import build_group
    from zoology.mixers.tally_orbit import OrbitField
    ckpt, seed = sys.argv[1], int(sys.argv[2])
    lens = [int(v) for v in (sys.argv[3] if len(sys.argv) > 3 else "128,2048,32768,131072").split(",")]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    n_tokens = len(build_group(GROUP)[1]) + 1
    model, vocab = build_model(dev)
    model.load_state_dict(torch.load(ckpt, map_location=dev), strict=True)
    orbits = [(n, m) for n, m in model.named_modules() if isinstance(m, OrbitField)]
    name0, orbit = orbits[0]
    assert "layers.0" in name0, f"first transport is {name0}, expected layer 0"
    rec = {"checkpoint": ckpt, "seed": seed, "layer": name0, "n_tokens": n_tokens}
    print(f"\n### compile  {ckpt}  seed {seed}  layer {name0}  tokens {n_tokens}  "
          f"transport layers {len(orbits)}")

    # Recover from learned operators and short data.
    t0 = time.time()
    Q, spread, states = token_operators(model, orbit, n_tokens, dev)
    tol, lo, hi = gap_tolerance(states)
    start = orbit.start.detach().double()
    start = start / start.norm()
    got = recover(Q.cpu(), start.cpu(), tol)
    rec.update(token_spread=spread, tol=tol, gap_lo=lo, gap_hi=hi)
    print(f"  token-constancy spread {spread:.2e}   frozen tol {tol:.3e}  (gap {lo:.2e} .. {hi:.2e})")
    if got is None:
        rec.update(recovery="FAIL: over budget")
        print(f"  RECOVERY FAILED: more than {KMAX} classes -- K1 falsified for this model")
        reps = table = None
    else:
        reps, table, words = got
        eta, delta_min = consistency(Q.cpu(), reps, table)
        ok = eta < delta_min / 2
        rec.update(K=reps.shape[0], eta=eta, Delta=delta_min, consistent=ok,
                   max_word=max(len(w) for w in words), recover_s=time.time() - t0)
        print(f"  recovered K={reps.shape[0]}  eta {eta:.3e}  Delta {delta_min:.3e}  "
              f"eta<Delta/2 {ok}  longest canonical word {rec['max_word']}")
        if not ok:
            rec["recovery"] = "FAIL: inconsistent"
            print("  RECOVERY INCONSISTENT -- K1 falsified for this model")
            table = None

    # Evaluate the original model.
    rows = {}
    for L in lens:
        rows[("O", L)] = evaluate(model, L, seed, vocab, dev)

    comp = None
    if table is not None:
        with torch.no_grad():
            V = orbit.read(orbit.state_norm(reps.float().to(dev)))              # (K, d_model)
        rec["K_quotient"] = moore(table, V.cpu())
        table_d = table.to(dev)
        comp = Compiled(orbit, table_d, V, 0)
    # Parallel and sequential executions agree exactly.
        tk = torch.randint(0, n_tokens, (4, 4096), generator=torch.Generator().manual_seed(7))
        par = map_prefix_scan(table, tk, 0).numpy()
        seq = map_sequential(table.numpy(), tk.numpy(), 0)
        rec["scan_agrees"] = bool((par == seq).all())
    # Confirm that the executor is in the forward path.
        comp.install()
        x = torch.randint(0, n_tokens, (2, SHORT), generator=torch.Generator().manual_seed(3)).to(dev)
        comp.ids = x
        with torch.no_grad():
            base = model(x)
            saved = comp.V.clone()
            comp.V.zero_()
            comp.ids = x
            moved = float((model(x) - base).abs().max())
            comp.V.copy_(saved)
        rec["intervention_moves_output"] = moved
        print(f"  quotient K={rec['K_quotient']}   scan agrees {rec['scan_agrees']}   "
              f"zeroing the table moves logits by {moved:.3f}")
        for L in lens:
            rows[("C", L)] = evaluate(model, L, seed, vocab, dev, comp=comp)
        comp.remove()

    # Black box comparator
    t1 = time.time()
    auto = blackbox_extract(model, n_tokens, dev)
    if auto is None:
        rec["E"] = "FAIL: over budget"
        print(f"  black-box extraction FAILED: more than {KMAX} classes")
    else:
        rec.update(E_K=int(auto[0].shape[1]), E_s=time.time() - t1)
        auto_d = (auto[0].to(dev), auto[1].to(dev))
        for L in lens:
            rows[("E", L)] = evaluate(model, L, seed, vocab, dev, automaton=auto_d)
        print(f"  black-box automaton K={rec['E_K']}")

    print(f"\n  {'L':>8} {'x':>5}   {'O acc':>7} {'O tail':>7}   {'C acc':>7} {'C tail':>7}   "
          f"{'E acc':>7} {'E tail':>7}")
    for L in lens:
        cells = []
        for arm in "OCE":
            r = rows.get((arm, L))
            cells.append(f"{r[0]:>7.4f} {r[1]:>7.4f}" if r else f"{'--':>7} {'--':>7}")
        print(f"  L{L:<7d} {L // SHORT:>4}x   " + "   ".join(cells))
    rec["rows"] = {f"{a}{L}": list(v) for (a, L), v in rows.items()}
    if ("O", SHORT) in rows and ("C", SHORT) in rows:
        rec["short_fit_drop"] = rows[("O", SHORT)][0] - rows[("C", SHORT)][0]
    out = ROOT / "results" / f"COMPILE-{GROUP}-orbit-gdp-s{seed}.json"
    out.write_text(json.dumps(rec, indent=2, default=float))
    print(f"\n  wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
