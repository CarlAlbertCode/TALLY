"""Separate the repaired generators from the learned no op transition.

Strictly causal: it completes the oracle repair by asking whether the combined repair needs both of its
changes. Supplied group structure, like the test it completes. Not a method.

Usage:  python tools/repair_split.py <checkpoint.pt> <seed>
"""
import json, pathlib, sys

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.compile_control import GROUP, build_model, evaluate_seq, token_operators
from tools.compile_compact import krylov
from tools.oracle_repair import RepairedTransport, group_structure, kazhdan, near_rep

LENS = (128, 2048, 32768, 131072)


def lift(U: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
    """An operator on the reachable subspace, extended by the identity on its complement."""
    d = U.shape[0]
    return U @ M @ U.T + (torch.eye(d, dtype=U.dtype) - U @ U.T)


def learned_token_operators(model, orbit, dev):
    """Layer-0 token operators exactly as the model builds them, in float32."""
    from zoology.mixers.tally_orbit import householder_pair
    got = {}
    h = orbit.register_forward_pre_hook(lambda m, a: got.__setitem__("h", a[0].detach()))
    with torch.no_grad():
        model(torch.arange(3, device=dev).view(1, 3))
        h.remove()
        raw = orbit.operator_head(orbit.input_norm(got["h"])).float()
        u, v = raw.chunk(2, dim=-1)
        return householder_pair(u, v, beta=orbit.beta)[0].cpu()


def main():
    from zoology.mixers.tally_orbit import OrbitField
    ckpt, seed = sys.argv[1], int(sys.argv[2])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, vocab = build_model(dev)
    model.load_state_dict(torch.load(ckpt, map_location=dev), strict=True)
    orbit = [m for _, m in model.named_modules() if isinstance(m, OrbitField)][0]
    Q, _, _ = token_operators(model, orbit, 3, dev)
    Q = Q.cpu()
    s0 = orbit.start.detach().double().cpu()
    s0 = s0 / s0.norm()
    mult, words, _, gen_idx = group_structure()
    U = krylov(Q, s0)
    Qw = torch.stack([U.T @ Q[a] @ U for a in range(Q.shape[0])])
    rho, iters, d1 = kazhdan(near_rep(Qw, words), mult)
    Qlearn = learned_token_operators(model, orbit, dev)
    Qsplit = torch.stack([Qlearn[0].double(), lift(U, rho[gen_idx[0]]), lift(U, rho[gen_idx[1]])])
    print(f"\n### split-repair (SUPPLIED group; generators repaired, no-op LEARNED)  {ckpt}  seed {seed}")
    print(f"  Kazhdan {iters} iterations -> defect {d1:.2e}")
    rec = {"checkpoint": ckpt, "seed": seed, "defect": d1}
    for name, dt in (("RG32", torch.float32), ("RG64", torch.float64)):
        patch = RepairedTransport(orbit, Qsplit, dt)
        patch.install()
        rows = {L: evaluate_seq(model, L, seed, vocab, dev, comp=patch) for L in LENS}
        patch.remove()
        rec[name] = {str(L): list(v) for L, v in rows.items()}
        for L, (a, t, k, n, _) in rows.items():
            print(f"  {name:<5} L{L:<7d} acc {a:.4f}  tail {t:.4f}   {k}/{n} seq perfect")
    out = ROOT / "results" / f"SPLIT-{GROUP}-orbit-gdp-s{seed}.json"
    out.write_text(json.dumps(rec, indent=2, default=float))
    print(f"\n  wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
