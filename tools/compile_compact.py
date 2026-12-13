"""Recover a compact exact action with m atoms from a trained checkpoint.

Seek a dictionary B (r x m), atom permutations Pi_a and coefficients c_0 with

    Q_a B ~= B Pi_a,        s_0 ~= U B c_0,

and execute c_t = Pi_(x_t) c_(t-1), z_t = Phi(U B c_t). m counts atoms, not configurations: a
permutation action on m atoms can have far more than m reachable configurations.

Recovery uses only the checkpoint's token operators, its start vector, and words of length <= 128
for the witness. It never forms the orbit of s_0, never enumerates group elements, and never sees
the group's name, table, generators or the 60-state compiled table. Every constant is frozen here.

Usage:  python tools/compile_compact.py <checkpoint.pt> <seed> [L1,L2,...]
"""
import itertools, json, pathlib, sys

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.compile_control import GROUP, SHORT, consistency, recover

KRYLOV_LEN, RANK_TOL = 4, 1e-3
FIX_LEN, FIX_TOL = 3, 0.1
M_MAX = 16
INTERTWINE_TOL, RECON_TOL, DEDUPE_TOL = 0.1, 0.05, 0.05
# Reject nearly cancelling atoms.
COND_MIN = 1e-2
WITNESS_CAP = 20


def krylov(Q: torch.Tensor, s0: torch.Tensor, max_len: int = KRYLOV_LEN, rtol: float = RANK_TOL):
    """Orthonormal basis of the span of s0 and its images under words of length <= max_len.

    Bounded by A**max_len vectors and by the dimension -- never by the size of s0's orbit.
    """
    vecs, frontier = [s0], [s0]
    for _ in range(max_len):
        frontier = [Q[a] @ v for v in frontier for a in range(Q.shape[0])]
        vecs += frontier
    U, S, _ = torch.linalg.svd(torch.stack(vecs, 1), full_matrices=False)
    return U[:, : int((S > rtol * S[0]).sum())]


def fixed_directions(Qw: torch.Tensor, max_len: int = FIX_LEN, tol: float = FIX_TOL):
    """Near-fixed directions of every short word product and every PAIR of them.

    A vector fixed by a subgroup H has an orbit of size |G|/|Stab| <= |G|/|H|, so these are the
    natural seeds for small orbits. The word list is fixed and does not grow with the group.
    """
    r, n_act = Qw.shape[1], Qw.shape[0]
    eye = torch.eye(r, dtype=Qw.dtype)
    mats = []
    for L in range(1, max_len + 1):
        for w in itertools.product(range(n_act), repeat=L):
            P = eye.clone()
            for a in w:
                P = Qw[a] @ P
            mats.append(P - eye)
    groups = [[m] for m in mats] + [[mats[i], mats[j]] for i in range(len(mats))
                                     for j in range(i + 1, len(mats))]
    cands = []
    for g in groups:
        _, S, Vh = torch.linalg.svd(torch.cat(g, 0))
        for k in range(S.shape[0]):
            if S[k] < tol:
                u = Vh[k] / Vh[k].norm()
                if all(abs(float(u @ v)) < 1 - 1e-6 for v in cands):
                    cands.append(u)
    return cands, len(mats), len(groups)


def _same_orbit(a: torch.Tensor, b: torch.Tensor, tol: float = DEDUPE_TOL) -> bool:
    return a.shape == b.shape and bool((torch.cdist(a, b).min(dim=1).values < tol).all())


def score(Qw: torch.Tensor, reps: torch.Tensor, sigma: torch.Tensor, s0w: torch.Tensor):
    """Relative intertwining residual, kernel residual, and reconstruction of the start."""
    B = reps.T                                                            # (r, m)
    nb = float(B.norm())
    inter = max(float((Qw[a] @ B - B[:, sigma[a]]).norm()) / nb for a in range(Qw.shape[0]))
    _, S, Vh = torch.linalg.svd(B)
    rank = int((S > 1e-8 * S[0]).sum())
    N = Vh[rank:].T                                                       # kernel basis (m, m-rank)
    kern = 0.0 if N.shape[1] == 0 else max(float((B[:, sigma[a]] @ N).norm()) / nb
                                            for a in range(Qw.shape[0]))
    c0 = torch.linalg.lstsq(B, s0w.unsqueeze(1)).solution.squeeze(1)
    recon = float((B @ c0 - s0w).norm() / s0w.norm())
    r = B.shape[0]
    cover = float(S[r - 1] / S[0]) if S.shape[0] >= r else 0.0    # must span all of W, well-conditioned
    return inter, kern, recon, c0, cover


def compact_recover(Q: torch.Tensor, s0: torch.Tensor, witness, m_max: int = M_MAX, grid=None):
    """The frozen compact-recovery procedure. Returns (best | None, log)."""
    from tools.compile_select import GRID
    grid = GRID if grid is None else grid
    U = krylov(Q, s0)
    Qw = torch.stack([U.T @ Q[a] @ U for a in range(Q.shape[0])])
    s0w = U.T @ s0
    seeds, n_words, n_groups = fixed_directions(Qw)
    log = {"r": U.shape[1], "n_words": n_words, "n_word_groups": n_groups, "n_seeds": len(seeds),
           "max_states_held": 0}
    orbits = []
    for u in seeds:
        for tol in grid:
            got = recover(Qw, u, float(tol), kmax=m_max)
            if got is None:
                continue
            reps, table, _ = got
            log["max_states_held"] = max(log["max_states_held"], reps.shape[0])
            m = reps.shape[0]
            eta, dmin = consistency(Qw, reps, table)
            if not eta < dmin / 2:
                continue            # merging was ambiguous at the representatives
            if not all(torch.equal(torch.sort(table[a]).values, torch.arange(m))
                       for a in range(table.shape[0])):
                continue
            if not any(_same_orbit(reps, o[0]) for o in orbits):
                orbits.append((reps, table))
    log["n_orbits"] = len(orbits)
    dicts = [(r, t) for r, t in orbits]
    for i in range(len(orbits)):
        for j in range(i + 1, len(orbits)):
            (ra, ta), (rb, tb) = orbits[i], orbits[j]
            if ra.shape[0] + rb.shape[0] <= m_max:
                dicts.append((torch.cat([ra, rb]), torch.cat([ta, tb + ra.shape[0]], dim=1)))
    kept = []
    for reps, sigma in dicts:
        inter, kern, recon, c0, cover = score(Qw, reps, sigma, s0w)
        if (inter < INTERTWINE_TOL and kern < INTERTWINE_TOL and recon < RECON_TOL
                and cover >= COND_MIN):
            kept.append({"m": reps.shape[0], "inter": inter, "kern": kern, "recon": recon,
                         "cover": cover, "reps": reps, "sigma": sigma, "c0": c0})
    kept.sort(key=lambda d: (d["m"], d["inter"]))
    log["n_dictionaries"], log["n_kept"] = len(dicts), len(kept)
    log["witnessed"] = []
    best = None
    for m in sorted({d["m"] for d in kept}):
        level = [d for d in kept if d["m"] == m][:WITNESS_CAP]
        for d in level:
            d["U"] = U
            agree = witness(d)
            log["witnessed"].append({"m": m, "inter": d["inter"], "recon": d["recon"], "agree": agree})
            if agree >= _thresh() and best is None:
                best = d
        if best is not None:
            break
    return best, log


def _thresh():
    from tools.compile_select import THRESH
    return THRESH


def atom_prefix_maps(sigma: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    """Accumulated atom permutation after every token, as full maps (b, n, m), by doubling."""
    b, n = tokens.shape
    m = sigma.shape[1]
    maps = sigma[tokens]
    ident = torch.arange(m, device=sigma.device).view(1, 1, m).expand(b, n, m)
    shift = 1
    while shift < n:
        maps = torch.gather(maps, 2, torch.cat([ident[:, :shift], maps[:, :-shift]], dim=1))
        shift *= 2
    return maps


class CompactCompiled:
    """Layer transport replaced by an integer permutation accumulator over m atoms.

    c_t[Sigma_t(k)] = c_0[k] moves fixed coefficients between atoms; nothing is rotated
    repeatedly, so no arithmetic error accumulates inside the controller.
    """

    def __init__(self, orbit, sigma, M, c0):
        self.orbit, self.sigma, self.M, self.c0 = orbit, sigma, M, c0
        self.ids, self._orig = None, orbit.forward

    def states(self, ids):
        maps = atom_prefix_maps(self.sigma, ids)
        c = torch.zeros(maps.shape, dtype=self.c0.dtype, device=maps.device)
        c.scatter_(2, maps, self.c0.expand(maps.shape))
        return c @ self.M.T                                               # (b, n, d)

    def forward(self, hidden, *args, **kwargs):
        if self.ids is None or self.ids.shape[:2] != hidden.shape[:2]:
            raise RuntimeError("CompactCompiled needs the current token ids (set .ids)")
        s = self.states(self.ids).float()
        z = self.orbit.read(self.orbit.state_norm(s).to(hidden.dtype))
        return self.orbit.inner(hidden + z, *args, **kwargs)

    def install(self):
        self.orbit.forward = self.forward

    def remove(self):
        self.orbit.forward = self._orig


def main():
    from tools.compile_control import build_model, evaluate_seq, token_operators
    from tools.compile_select import THRESH, WITNESS_N, WITNESS_SEED
    from zoology.mixers.tally_orbit import OrbitField
    ckpt, seed = sys.argv[1], int(sys.argv[2])
    lens = [int(v) for v in (sys.argv[3] if len(sys.argv) > 3 else "128,2048,32768,131072").split(",")]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, vocab = build_model(dev)
    model.load_state_dict(torch.load(ckpt, map_location=dev), strict=True)
    orbit = [m for _, m in model.named_modules() if isinstance(m, OrbitField)][0]
    Q, _, _ = token_operators(model, orbit, 3, dev)
    Q = Q.cpu()
    s0 = orbit.start.detach().double().cpu()
    s0 = s0 / s0.norm()
    x = torch.randint(0, 3, (WITNESS_N, SHORT), generator=torch.Generator().manual_seed(WITNESS_SEED)).to(dev)
    with torch.no_grad():
        ref = torch.cat([model(x[i:i + 32]).argmax(-1) for i in range(0, WITNESS_N, 32)])

    def build(d):
        M = (d["U"] @ d["reps"].T).to(dev)
        return CompactCompiled(orbit, d["sigma"].to(dev), M, d["c0"].to(dev))

    def witness(d):
        comp = build(d)
        comp.install()
        try:
            with torch.no_grad():
                outs = []
                for i in range(0, WITNESS_N, 32):
                    comp.ids = x[i:i + 32]
                    outs.append(model(x[i:i + 32]).argmax(-1))
        finally:
            comp.remove()
        return float((torch.cat(outs) == ref).float().mean())

    best, log = compact_recover(Q, s0, witness)
    print(f"\n### compact  {ckpt}  seed {seed}  r={log['r']}  words {log['n_words']}  "
          f"word-groups {log['n_word_groups']}  seeds {log['n_seeds']}  orbits {log['n_orbits']}  "
          f"dictionaries {log['n_dictionaries']} kept {log['n_kept']}  "
          f"max states ever held {log['max_states_held']} (budget {M_MAX})")
    for w in log["witnessed"][:12]:
        print(f"  witnessed m={w['m']:>2}  inter {w['inter']:.3f}  recon {w['recon']:.3f}  agree {w['agree']:.4f}")
    rec = {"checkpoint": ckpt, "seed": seed, "log": {k: v for k, v in log.items()}}
    if best is None:
        rec["CA1"] = "FAIL"
        print(f"  CA1 FAILED for this model: no dictionary with m <= {M_MAX} passed")
    else:
        comp = build(best)
        comp.install()
        rows = {L: evaluate_seq(model, L, seed, vocab, dev, comp=comp) for L in lens}
        comp.remove()
        rec.update(m=best["m"], inter=best["inter"], kern=best["kern"], recon=best["recon"],
                   rows={str(L): list(v) for L, v in rows.items()})
        print(f"\n  selected m={best['m']}  inter {best['inter']:.3f}  kern {best['kern']:.3f}  recon {best['recon']:.3f}")
        for L in lens:
            a, t, k, n, ub = rows[L]
            print(f"  L{L:<7d} {L // SHORT:>4}x   acc {a:.4f}  tail {t:.4f}   {k}/{n} sequences perfect"
                  + (f"  (95% UB on failure rate {ub:.3f})" if ub is not None else ""))
    out = ROOT / "results" / f"COMPACT-{GROUP}-orbit-gdp-s{seed}.json"
    out.write_text(json.dumps(rec, indent=2, default=float))
    print(f"\n  wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
