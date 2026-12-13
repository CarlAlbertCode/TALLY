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
    info['closed_orbit_sizes'] = [p.shape[1] for p in orbits]
    info['merged_rank_before_completion'] = 0 if axes is None else int(torch.linalg.matrix_rank(axes, tol=1e-6))
    if axes is not None and 0 < info['merged_rank_before_completion'] < r:
        rank = info['merged_rank_before_completion']
        U, _, _ = torch.linalg.svd(axes, full_matrices=True)
        complement = U[:, rank:]
        info['complement_seeds'] = complement.shape[1]
        for j in range(complement.shape[1]):
            extra = signed_orbit(complement[:, j], A, orbit_tol, cap=cap_mult*r)
            if extra is None:
                continue
            cols = [k for k in range(extra.shape[1]) if min(min(float((extra[:,k]-axes[:,i]).norm()), float((extra[:,k]+axes[:,i]).norm())) for i in range(axes.shape[1])) > orbit_tol]
            merged = torch.cat([axes, extra[:,cols]], dim=1)
            if merged.shape[1] <= cap_mult*r:
                axes = merged
                if int(torch.linalg.matrix_rank(axes, tol=1e-6)) == r:
                    info.update(axes=axes.shape[1], completion='orthogonal complement')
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
