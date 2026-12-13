"""Frame certificates: find axes the token actions permute up to sign, check them, and compose exactly."""
from __future__ import annotations

import itertools

import torch


def orthogonalise(M: torch.Tensor) -> torch.Tensor:
    U, _, Vh = torch.linalg.svd(M.double())
    return U @ Vh


def fixed_subspace(M: torch.Tensor, tol: float) -> torch.Tensor:
    r = M.shape[-1]
    _, S, Vh = torch.linalg.svd(M - torch.eye(r, dtype=M.dtype, device=M.device))
    return Vh[S < tol].T


def subspace_intersection(Fa: torch.Tensor, Fb: torch.Tensor, tol: float) -> torch.Tensor:
    """Orthonormal basis of Fa ∩ Fb (any dimension), by the principal angles between the two subspaces."""
    if Fa.shape[1] == 0 or Fb.shape[1] == 0:
        return Fa[:, :0]
    ev, vec = torch.linalg.eigh(Fa.T @ (Fb @ Fb.T) @ Fa)
    keep = ev > 1 - tol
    return Fa @ vec[:, keep]


def intersection_direction(Fa: torch.Tensor, Fb: torch.Tensor, tol: float) -> torch.Tensor | None:
    """The unit vector spanning Fa ∩ Fb if that intersection is (numerically) one-dimensional."""
    if Fa.shape[1] == 0 or Fb.shape[1] == 0:
        return None
    Pb = Fb @ Fb.T
    ev, vec = torch.linalg.eigh(Fa.T @ Pb @ Fa)
    close = ev > 1 - tol
    if int(close.sum()) != 1:
        return None
    x = Fa @ vec[:, close].squeeze(-1)
    return x / x.norm()


def orbit(v: torch.Tensor, gens: list[torch.Tensor], tol: float, cap: int) -> torch.Tensor | None:
    pts = [v]
    frontier = [v]
    while frontier:
        nxt = []
        for p in frontier:
            for A in gens:
                w = A @ p
                if min(float((w - q).norm()) for q in pts) > tol:
                    pts.append(w)
                    nxt.append(w)
                    if len(pts) > cap:
                        return None
        frontier = nxt
    return torch.stack(pts, dim=1)


def regular_simplex(n: int) -> torch.Tensor:
    """Canonical unit vertices (n - 1, n) of a regular simplex centred at the origin."""
    E = torch.eye(n, dtype=torch.float64) - 1.0 / n
    U, S, _ = torch.linalg.svd(E)
    B = U[:, : n - 1]
    V = B.T @ E
    return V / V.norm(dim=0, keepdim=True)


def regularise(P: torch.Tensor) -> torch.Tensor:
    """The exact regular simplex nearest the found frame, keeping its vertex order (orthogonal Procrustes)."""
    S = regular_simplex(P.shape[1])
    U, _, Vh = torch.linalg.svd(P @ S.T)
    return (U @ Vh) @ S


def invertible_mask(actions: torch.Tensor, tol: float = .1) -> torch.Tensor:
    """Select approximately orthogonal token actions."""
    r = actions.shape[-1]
    eye = torch.eye(r, dtype=actions.dtype, device=actions.device)
    return torch.tensor([float((a.T @ a - eye).abs().max()) < tol for a in actions.double()])


def find_axis_frame(actions: torch.Tensor, depth: int = 3, fix_tol: float = .15, int_tol: float = .05,
                    orbit_tol: float = .3, cap_mult: int = 6, _split: bool = True, pool_cap: int = 5_000,
                    fixed_cap: int = 200, candidate_cap: int = 50) -> tuple[torch.Tensor | None, dict]:
    """A frame of axes closed under the action up to sign."""
    keep = invertible_mask(actions)
    A = [orthogonalise(a) for a, k in zip(actions, keep) if k]
    r = actions.shape[-1]
    if not A:
        return None, {"reason": "no invertible token action to build a frame from"}
    gens = A + [a.T for a in A]
    capped = sum(len(gens) ** k for k in range(1, depth + 1)) > pool_cap
    pool, layer = list(gens), list(gens)
    for _ in range(depth - 1):
        if capped:
            layer = list(itertools.islice((x @ g for x in layer for g in gens), max(0, pool_cap - len(pool))))
        else:
            layer = [x @ g for x in layer for g in gens]
        pool += layer
    fixed, candidates = [], []

    def add(d):
        if capped and len(candidates) >= candidate_cap:
            return
        d = d / d.norm()
        if not any(min(float((d - q).norm()), float((d + q).norm())) < orbit_tol for q in candidates):
            candidates.append(d)

    for M in pool:
        F = fixed_subspace(M, fix_tol)
        if F.shape[1] == 1:
            add(F[:, 0])
        if capped and len(fixed) >= fixed_cap:
            continue
        if 0 < F.shape[1] < r and not any(F.shape == G.shape and float((F @ F.T - G @ G.T).norm()) < .1 for G in fixed):
            fixed.append(F)
    for a, k in zip(actions.double(), keep):
        if not k:
            U, S, _ = torch.linalg.svd(a)
            for j in range(int((S > fix_tol).sum())):
                add(U[:, j])
    for Fa, Fb in itertools.combinations(fixed, 2):
        d = intersection_direction(Fa, Fb, int_tol)
        if d is not None:
            add(d)
    info = {"pool": len(pool), "axis_candidates": len(candidates), "distinct_fixed_subspaces": len(fixed),
            "invertible_tokens": int(keep.sum()), "tokens": len(keep)}
    if capped:
        info.update(capped=True, pool_cap=pool_cap, fixed_cap=fixed_cap, candidate_cap=candidate_cap)
    orbits = [o for o in (signed_orbit(c, A, orbit_tol, cap=cap_mult * r) for c in candidates) if o is not None]
    for P in orbits:
        if int(torch.linalg.matrix_rank(P, tol=1e-6)) == r:
            info.update(axes=P.shape[1], orbits=1)
            return P, info
    axes, used = None, 0
    for P in orbits:
        if axes is None:
            axes = P
        else:
            add_cols = [k for k in range(P.shape[1])
                        if min(min(float((P[:, k] - axes[:, i]).norm()), float((P[:, k] + axes[:, i]).norm()))
                               for i in range(axes.shape[1])) > orbit_tol]
            if not add_cols:
                continue
            axes = torch.cat([axes, P[:, add_cols]], dim=1)
        used += 1
        if axes.shape[1] > cap_mult * r:
            axes, used = None, 0
            continue
        if int(torch.linalg.matrix_rank(axes, tol=1e-6)) == r:
            info.update(axes=axes.shape[1], orbits=used)
            return axes, info
    if _split:
        joint = fixed_subspace(A[0], fix_tol)
        for M in A[1:]:
            if joint.shape[1] == 0:
                break
            joint = subspace_intersection(joint, fixed_subspace(M, fix_tol), int_tol)
        if 0 < joint.shape[1] < r:
            W = torch.linalg.svd(torch.eye(r, dtype=joint.dtype) - joint @ joint.T)[0][:, : r - joint.shape[1]]
            inner, sub = find_axis_frame(torch.stack([W.T @ a.double() @ W for a in actions]), depth, fix_tol, int_tol,
                                        orbit_tol, cap_mult, _split=False, pool_cap=pool_cap, fixed_cap=fixed_cap,
                                        candidate_cap=candidate_cap)
            sub["split_off_fixed_directions"] = joint.shape[1]
            if inner is not None:
                out = torch.cat([W @ inner, joint], dim=1)
                sub["axes"] = out.shape[1]
                return out, sub
            info.update(sub)
    info["reason"] = "no orbit or union of orbits spans R^r within the cap"
    return None, info


def signed_orbit(v: torch.Tensor, gens: list[torch.Tensor], tol: float, cap: int) -> torch.Tensor | None:
    """Orbit of an axis under the generators, identifying x with -x."""
    pts = [v]
    frontier = [v]
    while frontier:
        nxt = []
        for p in frontier:
            for A in gens:
                w = A @ p
                if min(min(float((w - q).norm()), float((w + q).norm())) for q in pts) > tol:
                    pts.append(w)
                    nxt.append(w)
                    if len(pts) > cap:
                        return None
        frontier = nxt
    return torch.stack(pts, dim=1)


def axis_maps(actions: torch.Tensor, P: torch.Tensor, allow_functions: bool = False
              ) -> tuple[tuple[torch.Tensor, torch.Tensor] | None, dict]:
    """(map, sign) per token with A_t p_j ~ sign * p_{map(j)}, plus the certificate numbers."""
    m = P.shape[1]
    inner = P.T @ P
    off = inner[~torch.eye(m, dtype=torch.bool)].abs()
    half_distance = float(((2 - 2 * off.max()) ** .5) / 2) if m > 1 else 1.0
    maps, signs, worst, non_injective = [], [], 0.0, 0
    for a in actions:
        img = a.double() @ P
        score = P.T @ img
        pi = score.abs().argmax(0)
        if int(torch.unique(pi).numel()) != m:
            if not allow_functions:
                return None, {"reason": "a token does not act as a bijection of the axes",
                              "half_axis_distance": half_distance}
            non_injective += 1
        sg = torch.sign(score[pi, torch.arange(m)])
        sg = torch.where(sg == 0, torch.ones_like(sg), sg)
        worst = max(worst, float((img - sg * P[:, pi]).norm(dim=0).max()))
        maps.append(pi)
        signs.append(sg)
    cert = {"token_residual_max": worst, "half_axis_distance": half_distance, "axes": m,
            "non_injective_tokens": non_injective, "certified": worst < half_distance}
    if not cert["certified"]:
        return None, cert
    return (torch.stack(maps), torch.stack(signs)), cert


def compose_prefix_signed(perms: torch.Tensor, signs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact prefix products of signed permutations, newest applied last."""
    B, L, m = perms.shape
    P, S = perms, signs
    shift = 1
    ident = torch.arange(m, device=perms.device).expand(B, 1, m)
    while shift < L:
        older_p = torch.cat([ident.expand(B, shift, m), P[:, :-shift]], dim=1)
        older_s = torch.cat([torch.ones(B, shift, m, device=signs.device, dtype=signs.dtype), S[:, :-shift]], dim=1)
        S = torch.gather(S, -1, older_p) * older_s
        P = torch.gather(P, -1, older_p)
        shift *= 2
    return P, S


def act_signed(perms: torch.Tensor, signs: torch.Tensor, P: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """rho(g) s for signed permutations of a (possibly overcomplete) axis frame, through its pseudo-inverse."""
    a = (torch.linalg.pinv(P) @ s.double()).expand(*perms.shape[:-1], P.shape[1])
    b = torch.zeros_like(a).scatter_add_(-1, perms, a * signs)
    return b @ P.T


def find_frame(actions: torch.Tensor, depth: int = 3, fix_tol: float = .15, int_tol: float = .05,
               orbit_tol: float = .3, gram_tol: float = .1) -> tuple[torch.Tensor | None, dict]:
    """Label-free simplex frame (r, n) for token actions (T, r, r), or None with the reason."""
    A = [orthogonalise(a) for a in actions]
    r = A[0].shape[-1]
    n = r + 1
    gens = A + [a.T for a in A]
    pool = list(gens)
    layer = list(gens)
    for _ in range(depth - 1):
        layer = [x @ g for x in layer for g in gens]
        pool += layer
    fixed = []
    for M in pool:
        F = fixed_subspace(M, fix_tol)
        if 0 < F.shape[1] < r and not any(F.shape == G.shape and float((F @ F.T - G @ G.T).norm()) < .1 for G in fixed):
            fixed.append(F)
    info = {"pool": len(pool), "distinct_fixed_subspaces": len(fixed), "candidates": 0}
    seen = []
    for Fa, Fb in itertools.combinations(fixed, 2):
        d = intersection_direction(Fa, Fb, int_tol)
        if d is None:
            continue
        for s in (d, -d):
            if any(float((s - q).norm()) < orbit_tol for q in seen):
                continue
            seen.append(s)
            info["candidates"] += 1
            P = orbit(s, A, orbit_tol, cap=n)
            if P is None or P.shape[1] != n:
                continue
            gram = P.T @ P
            off = gram[~torch.eye(n, dtype=torch.bool)]
            if float((torch.diagonal(gram) - 1).abs().max()) < gram_tol and float((off + 1 / (n - 1)).abs().max()) < gram_tol:
                info["gram_residual"] = float(max((torch.diagonal(gram) - 1).abs().max(), (off + 1 / (n - 1)).abs().max()))
                exact = regularise(P)
                info["regularisation_distance"] = float((exact - P).norm(dim=0).max())
                return exact, info
    info["reason"] = "no candidate direction closes on a regular simplex of r + 1 vertices"
    return None, info


def token_permutations(actions: torch.Tensor, P: torch.Tensor) -> tuple[torch.Tensor | None, dict]:
    """(T, n) permutations with A_t p_j ~ p_{pi_t(j)}, plus the certificate numbers."""
    n = P.shape[1]
    half_distance = float(((2 + 2 / (n - 1)) ** .5) / 2)
    perms, worst = [], 0.0
    for a in actions:
        img = a.double() @ P
        pi = (P.T @ img).argmax(0)
        if int(torch.unique(pi).numel()) != n:
            return None, {"reason": "a token does not act as a bijection of the vertices", "half_vertex_distance": half_distance}
        worst = max(worst, float((img - P[:, pi]).norm(dim=0).max()))
        perms.append(pi)
    cert = {"token_residual_max": worst, "half_vertex_distance": half_distance, "certified": worst < half_distance}
    return (torch.stack(perms) if cert["certified"] else None), cert


def certified_state_count(perms: torch.Tensor, signs: torch.Tensor | None, cap: int = 200_000) -> int | str:
    """Number of distinct maps the certified token maps generate (breadth-first, exact integer composition)."""
    m = perms.shape[1]
    ident = (tuple(range(m)), tuple([1] * m))
    seen, frontier = {ident}, [ident]
    toks = [(tuple(perms[t].tolist()), tuple(int(v) for v in (signs[t] if signs is not None else torch.ones(m)).tolist()))
            for t in range(perms.shape[0])]
    while frontier:
        nxt = []
        for p, sg in frontier:
            for tp, ts in toks:
                q = tuple(tp[p[j]] for j in range(m))
                qs = tuple(ts[p[j]] * sg[j] for j in range(m))
                if (q, qs) not in seen:
                    seen.add((q, qs))
                    nxt.append((q, qs))
                    if len(seen) > cap:
                        return f">{cap}"
        frontier = nxt
    return len(seen)


def compose_prefix(leaves: torch.Tensor) -> torch.Tensor:
    """Exact prefix products of permutations, newest applied last: out[t] = leaves[t] o ..."""
    B, L, n = leaves.shape
    P = leaves
    shift = 1
    ident = torch.arange(n, device=leaves.device).expand(B, 1, n)
    while shift < L:
        older = torch.cat([ident.expand(B, shift, n), P[:, :-shift]], dim=1)
        P = torch.gather(P, -1, older)
        shift *= 2
    return P


def act(perms: torch.Tensor, P: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """rho(pi) s for a batch of permutations (..., n) and a vector s (r,), exactly through the frame."""
    n = P.shape[1]
    c = (n - 1) / n
    a = (P.T @ s.double()).expand(*perms.shape[:-1], n)
    b = torch.zeros_like(a).scatter_add_(-1, perms, a)
    return c * (b @ P.T)
