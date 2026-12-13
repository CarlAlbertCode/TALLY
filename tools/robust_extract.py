"""Noise tolerant black box automaton extraction.

An observation-table extractor in the style of WL* (Weiss, Goldberg & Yahav, NeurIPS 2019), adapted to a multiclass Moore
teacher whose predictions contain persistent, deterministic errors. Two arms share everything but the comparison and the
determinism step:

  observations  the teacher's top-1 label and its probability at the end of p.s for a fixed suffix set S (the multiclass
                analogue of WL*'s last-token probabilities): the empty suffix, every word of length 1 and 2, and N_RAND
                random suffixes of length RAND_LEN
  faithful      WL*'s comparison: two rows are equal when every entry agrees within variation tolerance T_FAITHFUL (same
                top-1 label, probabilities within t). Determinism by splitting clusters until every member of a cluster
                moves to the same cluster on every token (WL* steps 2 and 4; the clique step is omitted).
  robust        an entry conflicts when the top-1 labels differ and both observations are confident (probability > CONF);
                two rows are equal when at most a fraction rho of their jointly confident entries conflict. Clusters are
                re-centred on the majority label of their members, clusters with centres within rho merged, rows re-assigned,
                and each (cluster, token) goes to
                the majority successor -- evidence pooled over many different prefixes and continuations, never over
                repeated identical queries. The majority fraction is the consistency score.
  both          leader initialisation in prefix-length order (WL* processes prefixes by weight); closedness -- a cluster
                reached only by one-step extensions gets a representative added to P and extended (WL* step 1); each
                cluster outputs the plurality top-1 label of its members' own predictions, so it may disagree with the
                teacher's mistakes
  selection     a grid over rho (faithful: its single setting), chosen with the internal method's witness rule. No target
                labels, no group table, no state count.

No counterexample loop: under persistent errors WL*'s sampled equivalence queries return the teacher's own mistakes, and
adding their prefixes grows the table with them. The table is sampled once, to a fixed budget.
"""
import collections, pathlib, sys, time

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Settings fixed before evaluation.
M_PREFIX = 8192
LEN_RANGE = (1, 24)
N_RAND = 32
RAND_LEN = (3, 6)
CONF = 0.5
MIN_OVERLAP = 0.5          # a comparison needs at least this fraction of entries valid in both rows
RHO_GRID = (0.02, 0.05, 0.1, 0.2, 0.3)
T_FAITHFUL = 0.1
CONSISTENT = 0.9
CLOSE_ROUNDS = 4
LLOYD = 2
KMAX = 8192
TABLE_SEED = 20240
THRESH, RELATIVE = 0.999, 0.002
ELEMS = int(3e7)           # elements per (rows x centres x entries) chunk: keeps temporaries far below GPU memory


class OverBudget(Exception):
    pass


# Teachers
class ModelTeacher:
    """A trained model as a black box: top-1 label and probability at requested positions. Queries are right-padded
    with token 0; the model is causal, so padding never changes an output at or before a requested position."""

    def __init__(self, model, device, batch=2048):
        self.model, self.dev, self.batch = model, device, batch

    @torch.no_grad()
    def observe(self, X, pos):
        n = pos.shape[0]
        lab = np.full(pos.shape, -1, dtype=np.int64)
        prob = np.zeros(pos.shape, dtype=np.float32)
        bb, head = self.model.backbone, self.model.lm_head
        for i in range(0, n, self.batch):
            x = torch.from_numpy(np.ascontiguousarray(X[i:i + self.batch])).to(self.dev)
            p = torch.from_numpy(np.ascontiguousarray(pos[i:i + self.batch])).to(self.dev)
            h = bb(x)
            hp = h.gather(1, p.clamp_min(0).unsqueeze(-1).expand(-1, -1, h.shape[-1]))
            top = head(hp).float().softmax(-1).max(-1)
            ok = p >= 0
            lab[i:i + len(x)] = torch.where(ok, top.indices, torch.full_like(top.indices, -1)).cpu().numpy()
            prob[i:i + len(x)] = torch.where(ok, top.values, torch.zeros_like(top.values)).cpu().numpy()
        return lab, prob

    @torch.no_grad()
    def predict(self, X):
        from tools.scale_pipeline import predict
        b = max(1, 262144 // X.shape[1])                        # one 131,072-token sequence at a time
        return np.concatenate([predict(self.model, torch.from_numpy(X[i:i + b]).to(self.dev)).cpu().numpy()
                               for i in range(0, len(X), b)])


# Observation table
def sample_prefixes(nt, m, len_range, rng):
    base = [()] + [(a,) for a in range(nt)] + [(a, b) for a in range(nt) for b in range(nt)]
    lens = rng.integers(len_range[0], len_range[1] + 1, m)
    return list(dict.fromkeys(base + [tuple(rng.integers(0, nt, int(l)).tolist()) for l in lens]))


class Table:
    """Rows = prefixes, entries = the fixed suffix set. Entry 0 is the empty suffix, 1..nt single tokens, then pairs,
    then the random suffixes."""

    def __init__(self, teacher, nt, rand):
        self.teacher, self.nt, self.rand = teacher, nt, rand
        self.pairs = np.array([(a, b) for a in range(nt) for b in range(nt)], dtype=np.int64)
        self.E = 1 + nt + nt * nt + len(rand)
        self.words, self.index = [], {}
        self.lab = np.empty((0, self.E), dtype=np.int64)
        self.prob = np.empty((0, self.E), dtype=np.float32)
        self.tokens = 0

    def add(self, words):
        new = [w for w in dict.fromkeys(words) if w not in self.index]
        if not new:
            return 0
        nt, npair, nr = self.nt, len(self.pairs), len(self.rand)
        lab = np.full((len(new), self.E), -1, dtype=np.int64)
        prob = np.zeros((len(new), self.E), dtype=np.float32)
        rl = np.array([len(s) for s in self.rand], dtype=np.int64)
        R = np.zeros((nr, int(rl.max())), dtype=np.int64)
        for j, s in enumerate(self.rand):
            R[j, :len(s)] = s
        by_len = collections.defaultdict(list)
        for i, w in enumerate(new):
            by_len[len(w)].append(i)
        for l, idx in sorted(by_len.items()):
            n = len(idx)
            Pm = np.array([new[i] for i in idx], dtype=np.int64).reshape(n, l)
            Xp = np.concatenate([np.repeat(Pm, npair, 0), np.tile(self.pairs, (n, 1))], 1)
            pos = np.stack([np.full(n * npair, l - 1), np.full(n * npair, l), np.full(n * npair, l + 1)], 1)
            if l == 0:
                pos[:, 0] = -1
            lp, pp = self.teacher.observe(Xp, pos)
            lp, pp = lp.reshape(n, npair, 3), pp.reshape(n, npair, 3)
            first = [a * nt for a in range(nt)]                                   # the pair (a, 0) reads entry (a)
            lab[idx, 0], prob[idx, 0] = lp[:, 0, 0], pp[:, 0, 0]
            lab[np.ix_(idx, range(1, 1 + nt))] = lp[:, first, 1]
            prob[np.ix_(idx, range(1, 1 + nt))] = pp[:, first, 1]
            lab[np.ix_(idx, range(1 + nt, 1 + nt + npair))] = lp[:, :, 2]
            prob[np.ix_(idx, range(1 + nt, 1 + nt + npair))] = pp[:, :, 2]
            Xr = np.concatenate([np.repeat(Pm, nr, 0), np.tile(R, (n, 1))], 1)
            posr = (l + np.tile(rl, n) - 1).reshape(-1, 1)
            lr, pr = self.teacher.observe(Xr, posr)
            lab[np.ix_(idx, range(1 + nt + npair, self.E))] = lr.reshape(n, nr)
            prob[np.ix_(idx, range(1 + nt + npair, self.E))] = pr.reshape(n, nr)
            self.tokens += n * npair * (l + 2) + n * int((l + rl).sum())
        base = len(self.words)
        for i, w in enumerate(new):
            self.index[w] = base + i
        self.words += new
        self.lab = np.concatenate([self.lab, lab])
        self.prob = np.concatenate([self.prob, prob])
        return len(new)


# Clustering
def distances(la, pa, va, lc, pc, vc, faithful):
    """(a, k): fraction of jointly valid entries that conflict; 1 when too few entries are valid in both to judge."""
    both = va[:, None] & vc[None]
    diff = la[:, None] != lc[None]
    if faithful:
        diff = diff | ((pa[:, None] - pc[None]).abs() > T_FAITHFUL)
    n = both.sum(-1, dtype=torch.int16)
    frac = (both & diff).sum(-1, dtype=torch.int16).float() / n.clamp_min(1).float()
    return torch.where(n >= int(MIN_OVERLAP * la.shape[1]), frac, torch.ones_like(frac))


def nearest(la, pa, va, C, faithful):
    lc, pc, vc = C
    step = max(1, ELEMS // max(1, lc.shape[0] * lc.shape[1]))
    best = torch.empty(len(la), device=la.device)
    arg = torch.empty(len(la), dtype=torch.long, device=la.device)
    for i in range(0, len(la), step):
        b, a = distances(la[i:i + step], pa[i:i + step], va[i:i + step], lc, pc, vc, faithful).min(1)
        best[i:i + step], arg[i:i + step] = b, a
    return best, arg


def leader(ids, L, P, V, C, rho, faithful, kmax, block=512):
    """Assign rows `ids` (in order) to existing centres within rho, else make them leaders of new clusters."""
    assign = torch.full((len(ids),), -1, dtype=torch.long, device=L.device)
    for s in range(0, len(ids), block):
        blk = ids[s:s + block]
        la, pa, va = L[blk], P[blk], V[blk]
        ok = torch.zeros(len(blk), dtype=torch.bool, device=L.device)
        if C[0].shape[0]:
            best, arg = nearest(la, pa, va, C, faithful)
            ok = best <= rho
            hit = ok.nonzero().squeeze(1)
            assign[s + hit] = arg[hit]
        rest = (~ok).nonzero().squeeze(1)
        if len(rest):
            Dr = distances(la[rest], pa[rest], va[rest], la[rest], pa[rest], va[rest], faithful).cpu().numpy()
            k0, leaders, lid = C[0].shape[0], [], np.empty(len(rest), dtype=np.int64)
            for i in range(len(rest)):
                if leaders:
                    d = Dr[i, leaders]
                    j = int(d.argmin())
                    if d[j] <= rho:
                        lid[i] = k0 + j
                        continue
                leaders.append(i)
                lid[i] = k0 + len(leaders) - 1
            assign[s + rest] = torch.from_numpy(lid).to(L.device)
            new = rest[leaders]
            C = (torch.cat([C[0], la[new]]), torch.cat([C[1], pa[new]]), torch.cat([C[2], va[new]]))
            if C[0].shape[0] > kmax:
                raise OverBudget
    return assign, C


def plurality(keys_a, keys_b, nb, weights_valid=None):
    """For each a: the most frequent b, its count, and the total count."""
    key = keys_a * nb + keys_b
    uk, cnt = torch.unique(key, return_counts=True)
    ka, kb = uk // nb, uk % nb
    order = torch.argsort(ka * (cnt.max() + 1) + cnt)
    ka, kb, cnt = ka[order], kb[order], cnt[order]
    last = torch.ones_like(ka, dtype=torch.bool)
    last[:-1] = ka[1:] != ka[:-1]
    tot = torch.zeros(int(ka.max()) + 1, dtype=torch.long, device=ka.device).index_add_(0, ka, cnt)
    return ka[last], kb[last], cnt[last], tot[ka[last]]


def majority_centres(L, V, assign, K):
    """Majority label per (cluster, entry) over valid entries; an entry is valid when the majority is a clear one."""
    E = L.shape[1]
    r, e = V.nonzero(as_tuple=True)
    nb = int(L.max().item()) + 2
    ce, lb, cnt, tot = plurality(assign[r] * E + e, L[r, e], nb)
    lc = torch.full((K * E,), -1, dtype=torch.long, device=L.device)
    vc = torch.zeros(K * E, dtype=torch.bool, device=L.device)
    lc[ce], vc[ce] = lb, cnt * 2 > tot
    return lc.view(K, E), torch.zeros(K, E, device=L.device), vc.view(K, E)


def compact(assign):
    _, inv = torch.unique(assign, return_inverse=True)
    return inv


def merged(L, V, assign, rho):
    """Merge clusters whose majority centres are within rho (connected components). The leader pass compares rows with
    noisy leader rows, so one state can start as several clusters; centres pooled over their members reunite them.
    Different states' centres conflict on almost every entry and never meet."""
    K = int(assign.max()) + 1
    lc, pc, vc = majority_centres(L, V, assign, K)
    parent = list(range(K))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    step = max(1, ELEMS // max(1, K * lc.shape[1]))
    for i in range(0, K, step):
        ii, jj = (distances(lc[i:i + step], pc[i:i + step], vc[i:i + step], lc, pc, vc, False) <= rho).nonzero(as_tuple=True)
        for a, b in zip((ii + i).tolist(), jj.tolist()):
            if a < b:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
    root = torch.tensor([find(x) for x in range(K)], device=assign.device)
    return compact(root[assign])


# Extraction
def fit(tab, P0, nt, rho, faithful, kmax, dev):
    """Cluster the table at one tolerance and build the automaton. Returns a dict, or raises OverBudget."""
    def tensors():
        L = torch.from_numpy(tab.lab).to(dev)
        P = torch.from_numpy(tab.prob).to(dev)
        V = (L >= 0) if faithful else ((L >= 0) & (P > CONF))
        return L, P, V

    L, P, V = tensors()
    lens = torch.tensor([len(w) for w in tab.words], device=dev)
    order = torch.argsort(lens * len(lens) + torch.arange(len(lens), device=dev))
    empty = (torch.empty(0, tab.E, dtype=torch.long, device=dev), torch.empty(0, tab.E, device=dev),
             torch.empty(0, tab.E, dtype=torch.bool, device=dev))
    a, C = leader(order, L, P, V, empty, rho, faithful, kmax)
    assign = torch.empty_like(a)
    assign[order] = a
    if not faithful:
        for _ in range(LLOYD):
            assign = merged(L, V, compact(assign), rho)
            C = majority_centres(L, V, assign, int(assign.max()) + 1)
            best, arg = nearest(L, P, V, C, False)
            ok = best <= rho
            assign = torch.where(ok, arg, torch.full_like(arg, -1))
            left = (~ok).nonzero().squeeze(1)
            if len(left):
                left = left[torch.argsort(lens[left] * len(lens) + left)]
                a2, _ = leader(left, L, P, V, empty, rho, False, kmax)
                assign[left] = a2 + int(assign.max()) + 1
            assign = compact(assign)
            if int(assign.max()) + 1 > kmax:
                raise OverBudget
        assign = merged(L, V, assign, rho)
        C = majority_centres(L, V, assign, int(assign.max()) + 1)

    Pset = set(P0)
    for _ in range(CLOSE_ROUNDS):                               # closedness
        K = int(assign.max()) + 1
        inP = torch.tensor([w in Pset for w in tab.words], device=dev)
        has = torch.zeros(K, dtype=torch.bool, device=dev)
        has[assign[inP]] = True
        lacking = (~has).nonzero().squeeze(1)
        if not len(lacking):
            break
        reps = []
        for c in lacking.tolist():
            mem = (assign == c).nonzero().squeeze(1)
            reps.append(int(mem[torch.argmin(lens[mem])]))
        newP = [tab.words[r] for r in reps]
        Pset.update(newP)
        n0 = len(tab.words)
        tab.add([w + (s,) for w in newP for s in range(nt)])
        if len(tab.words) > n0:
            L, P, V = tensors()
            lens = torch.tensor([len(w) for w in tab.words], device=dev)
            ids = torch.arange(n0, len(tab.words), device=dev)
            best, arg = nearest(L[ids], P[ids], V[ids], C, faithful)
            ok = best <= rho
            add = torch.where(ok, arg, torch.full_like(arg, -1))
            left = (~ok).nonzero().squeeze(1)
            if len(left):
                a2, C2 = leader(ids[left], L, P, V, C, rho, faithful, kmax)
                add[left] = a2
                if faithful:
                    C = C2
            assign = torch.cat([assign, add])
            if not faithful:
                assign = compact(assign)
                C = majority_centres(L, V, assign, int(assign.max()) + 1)

    Pl = sorted(Pset, key=lambda w: (len(w), w))
    pid = torch.tensor([tab.index[w] for w in Pl], device=dev)
    sid = torch.tensor([[tab.index[w + (s,)] for s in range(nt)] for w in Pl], device=dev)
    if faithful:                                                # WL* determinism: split until deterministic
        for _ in range(64):
            assign = compact(assign)
            K = int(assign.max()) + 1
            if K > kmax:
                raise OverBudget
            key = torch.cat([assign[pid].unsqueeze(1), assign[sid]], 1)
            _, part = torch.unique(key, dim=0, return_inverse=True)
            nparts = torch.unique(torch.stack([assign[pid], part], 1), dim=0)[:, 0].bincount(minlength=K)
            if int(nparts.max()) <= 1:
                break
            big, bigpart, _, _ = plurality(assign[pid], part, int(part.max()) + 1)
            owner = torch.full((K,), -1, dtype=torch.long, device=dev)
            owner[big] = bigpart
            new = owner[assign] + 0
            new[pid] = part
            assign = compact(torch.where(new >= 0, new, part.max() + 1 + assign))
        else:
            raise OverBudget
    assign = compact(assign)
    K = int(assign.max()) + 1
    if K > kmax:
        raise OverBudget
    src = assign[pid].repeat_interleave(nt) * nt + torch.arange(nt, device=dev).repeat(len(pid))
    cs, succ, cnt, tot = plurality(src, assign[sid].reshape(-1), K)
    delta = torch.full((nt, K), -1, dtype=torch.long, device=dev)
    delta[cs % nt, cs // nt] = succ
    consistency = float(cnt.sum()) / float(tot.sum())
    missing = int((delta < 0).sum())
    delta = torch.where(delta < 0, torch.arange(K, device=dev).expand(nt, K), delta)
    e0 = (L[:, 0] >= 0).nonzero().squeeze(1)
    oc, ol, _, _ = plurality(assign[e0], L[e0, 0], int(L.max()) + 2)
    out = torch.full((K,), -1, dtype=torch.long, device=dev)
    out[oc] = ol
    return {"K": K, "delta": delta.cpu().numpy(), "out": out.cpu().numpy(), "j0": int(assign[tab.index[()]]),
            "consistency": consistency, "missing": missing, "assign": assign.cpu().numpy(), "P": len(Pset),
            "n_rows": len(tab.words)}


def run_automaton(delta, out, j0, X):
    from tools.compile_control import map_sequential
    return out[map_sequential(delta, np.asarray(X), j0)]


def extract(teacher, nt, witness_words, witness_ref, faithful=False, dev="cuda", seed=TABLE_SEED, m_prefix=M_PREFIX,
            len_range=LEN_RANGE, n_rand=N_RAND, rand_len=RAND_LEN, rho_grid=RHO_GRID, kmax=KMAX, verbose=False):
    """The whole procedure: table, one fit per tolerance, witness agreement, both selection rules."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    rand = [tuple(rng.integers(0, nt, int(rng.integers(rand_len[0], rand_len[1] + 1))).tolist()) for _ in range(n_rand)]
    P0 = sample_prefixes(nt, m_prefix, len_range, rng)
    tab = Table(teacher, nt, rand)
    tab.add(P0 + [w + (s,) for w in P0 for s in range(nt)])
    if verbose:
        print(f"    table: {len(tab.words)} rows, {tab.tokens / 1e6:.1f}M tokens, {time.perf_counter() - t0:.1f}s", flush=True)
    cands = []
    for rho in ((0.0,) if faithful else rho_grid):
        t1 = time.perf_counter()
        try:
            f = fit(tab, P0, nt, rho, faithful, kmax, dev)
        except OverBudget:
            cands.append({"rho": rho, "K": None, "status": "over budget"})
            if verbose:
                print(f"    rho {rho}: over budget after {time.perf_counter() - t1:.1f}s", flush=True)
            continue
        if verbose:
            print(f"    rho {rho}: K {f['K']}  consistency {f['consistency']:.4f}  {time.perf_counter() - t1:.1f}s", flush=True)
        agree = float((run_automaton(f["delta"], f["out"], f["j0"], witness_words) == witness_ref).mean())
        f.update(rho=rho, agree=agree,
                 status="ok" if f["consistency"] >= CONSISTENT else "inconsistent")
        cands.append(f)
    ok = [c for c in cands if c["status"] == "ok"]
    prim = [c for c in ok if c["agree"] >= THRESH]
    best = max([c["agree"] for c in ok], default=None)
    sec = [c for c in ok if best is not None and c["agree"] >= best - RELATIVE]
    pick = lambda cs: min(cs, key=lambda c: (c["K"], -c["agree"])) if cs else None
    return {"candidates": cands, "primary": pick(prim), "secondary": pick(sec), "tokens": tab.tokens,
            "rows": len(tab.words), "wall_s": time.perf_counter() - t0, "table": tab}


def structure(fitres, tab, T, s0, labels_of=None):
    """Post hoc, with ground truth: map each extracted state to the majority true state of its members, then check the
    map is a bijection and the transitions and outputs are right."""
    from tools.synthetic_teachers import true_states
    words = tab.words[:fitres["n_rows"]]                         # later fits may have added rows
    assign = fitres["assign"]
    L = max(1, max(len(w) for w in words))
    X = np.zeros((len(words), L), dtype=np.int64)
    ln = np.array([len(w) for w in words])
    for i, w in enumerate(words):
        X[i, :len(w)] = w
    st = true_states(T, s0, X)
    truth = np.where(ln > 0, st[np.arange(len(words)), np.maximum(ln - 1, 0)], s0)
    K, order = fitres["K"], T.shape[1]
    u, cnt = np.unique(assign.astype(np.int64) * order + truth, return_counts=True)
    cl, tr = u // order, u % order
    idx = np.lexsort((cnt, cl))
    last = np.r_[cl[idx][1:] != cl[idx][:-1], True]
    m = np.full(K, -1)
    m[cl[idx][last]] = tr[idx][last]
    purity = np.zeros(K)
    purity[cl[idx][last]] = cnt[idx][last] / np.bincount(cl, weights=cnt, minlength=K)[cl[idx][last]]
    bij = K == order and len(set(m.tolist())) == order
    delta, out = fitres["delta"], fitres["out"]
    trans = float((m[delta] == T[:, m]).mean())
    outs = float(np.mean(out == (m if labels_of is None else labels_of[m])))
    return {"bijective": bool(bij), "transitions_correct": trans, "outputs_correct": outs,
            "min_purity": float(purity.min()), "start_correct": bool(m[fitres["j0"]] == s0)}
