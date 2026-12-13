"""Oracle repair: replace the learned layer 0 action with the nearest exact representation of the
group, in the learned coordinates, and ask whether the frozen host accepts it.

This diagnostic uses the benchmark group's multiplication table and canonical words. It is a
sufficiency test, not a method.

Construction (Grove-Karcher-Ruh / Kazhdan averaging). From the learned near-representation
rho0(g) = Q_{w_g} on the start's Krylov subspace W (w_g a canonical GENERATOR-ONLY word), iterate

    rho_{k+1}(h) = polar( mean_g rho_k(g)^T rho_k(g h) )

An exact representation is a fixed point, so the iteration moves the learned operators only as far as
their relation defects require, and stays in the learned basis -- which is what makes a failure of the
host interpretable rather than an artefact of an incompatible repair.

Arms (original continuous model, layer-0 operators replaced, everything else frozen):
  FAITH  the learned operators through the same execution path; must reproduce the original
  R32    exact representation, prefix products in float32 (the model's own precision)
  R64    exact representation, prefix products in float64
The no-op token uses rho(e) = I in R32/R64. Also reported: the learned near-representation's FULL
homomorphism defect max_{g,h} ||rho(g) rho(h) - rho(gh)||, which certifies every relation of the
group rather than only the generators' orders, and the repair distance.

Usage:  python tools/oracle_repair.py <checkpoint.pt> <seed>
"""
import json, pathlib, sys

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.compile_control import GROUP, build_model, evaluate_seq, token_operators
from tools.compile_compact import krylov

LENS = (128, 2048, 32768, 131072)


def hom_defect(rho: torch.Tensor, mult: torch.Tensor) -> float:
    """max over all pairs (g, h) of ||rho(g) rho(h) - rho(gh)||_2 -- every relation at once."""
    prod = torch.einsum("gij,hjk->ghik", rho, rho)
    return float(torch.linalg.matrix_norm(prod - rho[mult], ord=2).max())


def kazhdan(rho: torch.Tensor, mult: torch.Tensor, iters: int = 200, tol: float = 1e-13):
    """Average an orthogonal near-representation to an exact one in the same basis."""
    d = hom_defect(rho, mult)
    for it in range(iters):
        if d < tol:
            return rho, it, d
        avg = torch.einsum("gji,ghjk->hik", rho, rho[mult]) / rho.shape[0]
        U, _, Vh = torch.linalg.svd(avg)
        rho = U @ Vh
        d = hom_defect(rho, mult)
    return rho, iters, d


def group_structure():
    """Multiplication table, canonical words, identity index, generator element indices."""
    from tools.compile_oracle import symbolic_control
    from zoology.data.word_problems import _compose, build_group
    identity, gens, index = build_group(GROUP)
    elems = sorted(index, key=index.get)
    mult = torch.tensor([[index[_compose(g, h)] for h in elems] for g in elems])
    _, words, j0 = symbolic_control(GROUP)
    return mult, words, j0, [index[g] for g in gens]


def near_rep(Qw: torch.Tensor, words: dict) -> torch.Tensor:
    r = Qw.shape[1]
    rho = torch.empty(len(words), r, r, dtype=Qw.dtype)
    for k, w in words.items():
        M = torch.eye(r, dtype=Qw.dtype)
        for a in w:
            M = Qw[a] @ M
        rho[k] = M
    return rho


class RepairedTransport:
    """Layer-0 transport with token operators supplied as fixed matrices, at a chosen precision."""

    def __init__(self, orbit, Qfull: torch.Tensor, dtype: torch.dtype):
        self.orbit, self.Qfull, self.dtype = orbit, Qfull, dtype
        self.ids, self._orig = None, orbit.forward

    def forward(self, hidden, *args, **kwargs):
        from zoology.mixers.tally_orbit import prefix_operator_scan
        o = self.orbit
        if self.ids is None or self.ids.shape[:2] != hidden.shape[:2]:
            raise RuntimeError("RepairedTransport needs the current token ids (set .ids)")
        ops = self.Qfull.to(hidden.device, self.dtype)[self.ids]
        start = o.start.to(self.dtype)
        start = start / start.norm().clamp_min(1e-6)
        state = (prefix_operator_scan(ops) @ start).float()
        return o.inner(hidden + o.read(o.state_norm(state).to(hidden.dtype)), *args, **kwargs)

    def install(self):
        self.orbit.forward = self.forward

    def remove(self):
        self.orbit.forward = self._orig


def main():
    from zoology.mixers.tally_orbit import OrbitField, householder_pair
    ckpt, seed = sys.argv[1], int(sys.argv[2])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, vocab = build_model(dev)
    model.load_state_dict(torch.load(ckpt, map_location=dev), strict=True)
    orbit = [m for _, m in model.named_modules() if isinstance(m, OrbitField)][0]
    Q, _, _ = token_operators(model, orbit, 3, dev)
    Q = Q.cpu()
    s0 = orbit.start.detach().double().cpu()
    s0 = s0 / s0.norm()
    mult, words, j0, gen_idx = group_structure()
    U = krylov(Q, s0)
    Qw = torch.stack([U.T @ Q[a] @ U for a in range(Q.shape[0])])
    rho0 = near_rep(Qw, words)
    d0 = hom_defect(rho0, mult)
    rho, iters, d1 = kazhdan(rho0, mult)
    repair_gen = max(float(torch.linalg.matrix_norm(rho[gen_idx[a - 1]] - Qw[a], ord=2))
                     for a in range(1, Qw.shape[0]))
    repair_all = float(torch.linalg.matrix_norm(rho - rho0, ord=2).max())
    ident = float(torch.linalg.matrix_norm(rho[j0] - torch.eye(rho.shape[1], dtype=rho.dtype), ord=2))
    comp_off = torch.eye(Q.shape[1], dtype=Q.dtype) - U @ U.T
    Qstar = torch.stack([U @ (torch.eye(rho.shape[1], dtype=rho.dtype) if a == 0 else rho[gen_idx[a - 1]]) @ U.T
                         + comp_off for a in range(Q.shape[0])])
    print(f"\n### oracle-repair (SUPPLIED group structure -- not a method)  {ckpt}  seed {seed}")
    print(f"  learned near-rep FULL homomorphism defect {d0:.4e}   (all {rho0.shape[0]}^2 pairs)")
    print(f"  Kazhdan: {iters} iterations -> exact defect {d1:.2e}   rho(e) vs I {ident:.2e}")
    print(f"  repair distance: generators {repair_gen:.4f}   max over all elements {repair_all:.4f}")
    rec = {"checkpoint": ckpt, "seed": seed, "hom_defect_learned": d0, "hom_defect_exact": d1,
           "iterations": iters, "repair_gen": repair_gen, "repair_all": repair_all}

    # Build the learned operators through the same execution path.
    with torch.no_grad():
        emb = []
        x = torch.arange(3, device=dev).view(1, 3)
        got = {}
        h = orbit.register_forward_pre_hook(lambda m, a: got.__setitem__("h", a[0].detach()))
        model(x)
        h.remove()
        raw = orbit.operator_head(orbit.input_norm(got["h"])).float()
        u, v = raw.chunk(2, dim=-1)
        Qlearn = householder_pair(u, v, beta=orbit.beta)[0].cpu()        # (3, d, d) float32, as trained
    arms = {"FAITH": (Qlearn, torch.float32, (128, 2048)),
            "R32": (Qstar, torch.float32, LENS), "R64": (Qstar, torch.float64, LENS)}
    for name, (Qf, dt, lens) in arms.items():
        patch = RepairedTransport(orbit, Qf, dt)
        patch.install()
        rows = {L: evaluate_seq(model, L, seed, vocab, dev, comp=patch) for L in lens}
        patch.remove()
        rec[name] = {str(L): list(v) for L, v in rows.items()}
        for L, (a, t, k, n, _) in rows.items():
            print(f"  {name:<6} L{L:<7d} acc {a:.4f}  tail {t:.4f}   {k}/{n} seq perfect")
    out = ROOT / "results" / f"REPAIR-{GROUP}-orbit-gdp-s{seed}.json"
    out.write_text(json.dumps(rec, indent=2, default=float))
    print(f"\n  wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
