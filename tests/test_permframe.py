"""Permutation-frame regeneration (tools/permframe.py): discovery, certificate, refusals and exactness."""
import pathlib
import sys
import unittest

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from permframe import act, compose_prefix, find_frame, orthogonalise, token_permutations  # noqa: E402


def cycle(n, cyc):
    p = list(range(n))
    for i, a in enumerate(cyc):
        p[a] = cyc[(i + 1) % len(cyc)]
    return tuple(p)


def compose(left, right):
    return tuple(left[right[i]] for i in range(len(left)))


def standard(n, gens, noise, seed, extra_trivial=False):
    g = torch.Generator().manual_seed(seed)
    ones = torch.ones(n, 1, dtype=torch.float64) / n ** .5
    U = torch.linalg.qr(torch.cat([ones, torch.randn(n, n - 1, generator=g, dtype=torch.float64)], 1))[0][:, 1:]
    mats, exact = [], []
    for p in [tuple(range(n))] + gens:
        perm = torch.zeros(n, n, dtype=torch.float64)
        for i in range(n):
            perm[p[i], i] = 1.0
        R = U.T @ perm @ U
        if extra_trivial:
            R = torch.block_diag(R, torch.ones(1, 1, dtype=torch.float64))
        exact.append(R)
    r = exact[0].shape[0]
    Q = orthogonalise(torch.randn(r, r, generator=g, dtype=torch.float64))
    exact = [Q @ R @ Q.T for R in exact]
    noisy = torch.stack([orthogonalise(R + noise * torch.randn(r, r, generator=g, dtype=torch.float64) / r) for R in exact])
    return noisy, torch.stack(exact), [tuple(range(n))] + gens, Q, U


GROUPS = {
    "a5": (5, [cycle(5, (0, 1, 2)), cycle(5, (2, 3, 4))]),
    "s7": (7, [cycle(7, (0, 1, 2)), cycle(7, (2, 3, 4)), cycle(7, (3, 4, 5)), cycle(7, (4, 5, 6)), cycle(7, (0, 1))]),
    "s9": (9, [cycle(9, (i, i + 1, i + 2)) for i in (0, 2, 3, 4, 5, 6)] + [cycle(9, (0, 1))]),
}


class PermFrame(unittest.TestCase):
    def test_frame_found_and_certified(self):
        for name, (n, gens) in GROUPS.items():
            noisy, _, _, _, _ = standard(n, gens, .02, seed=1)
            P, info = find_frame(noisy)
            self.assertIsNotNone(P, f"{name}: {info}")
            self.assertEqual(P.shape, (n - 1, n))
            perms, cert = token_permutations(noisy, P)
            self.assertIsNotNone(perms, f"{name}: {cert}")
            self.assertTrue(torch.equal(perms[0], torch.arange(n)), f"{name}: the no-op must be the identity")

    def test_exact_at_131072_positions(self):
        n, gens = GROUPS["s7"]
        noisy, exact, table, Q, U = standard(n, gens, .02, seed=2)
        P, _ = find_frame(noisy)
        perms, _ = token_permutations(noisy, P)

        true_vertices = Q @ U.T @ (torch.eye(n, dtype=torch.float64) - 1.0 / n)
        true_vertices = true_vertices / true_vertices.norm(dim=0, keepdim=True)
        sigma = (true_vertices.T @ P).abs().argmax(0)
        self.assertEqual(int(torch.unique(sigma).numel()), n)
        L = 1 << 17
        word = torch.randint(0, len(table), (L,), generator=torch.Generator().manual_seed(3))
        prefix = compose_prefix(perms[word].unsqueeze(0))[0]
        s0 = torch.randn(n - 1, generator=torch.Generator().manual_seed(4), dtype=torch.float64)
        s0 = s0 / s0.norm()
        g, drift, errors = tuple(range(n)), s0.clone(), []
        for t in range(L):
            g = compose(table[int(word[t])], g)
            drift = noisy[word[t]] @ drift
            if t % 4096 == 4095:

                got = [int(sigma[int(prefix[t][j])]) for j in range(n)]
                want = [g[int(sigma[j])] for j in range(n)]
                self.assertEqual(got, want, f"position {t}")
                perm = torch.zeros(n, n, dtype=torch.float64)
                for i in range(n):
                    perm[g[i], i] = 1.0
                truth = Q @ (U.T @ perm @ U) @ Q.T @ s0
                errors.append(float((act(prefix[t], P, s0) - truth).norm()))
        self.assertEqual(len(errors), 32)
        self.assertLess(max(errors), .1)
        self.assertGreater(float((drift - truth).norm()), .3, "the noisy float product should have drifted")

    def test_refusals(self):
        g = torch.Generator().manual_seed(5)
        cases = {
            "random orthogonal": torch.stack([orthogonalise(torch.randn(4, 4, generator=g, dtype=torch.float64)) for _ in range(3)]),
            "irrational rotations": torch.stack([torch.linalg.matrix_exp(torch.tensor(
                [[0, a, 0, 0], [-a, 0, 0, 0], [0, 0, 0, b], [0, 0, -b, 0]], dtype=torch.float64))
                for a, b in ((0.0, 0.0), (2 ** .5, 3 ** .5), (5 ** .5, 7 ** .5))]),
            "standard plus trivial": standard(5, GROUPS["a5"][1], .02, seed=6, extra_trivial=True)[0],
        }
        for name, actions in cases.items():
            P, info = find_frame(actions)
            if P is not None:
                perms, cert = token_permutations(actions, P)
                self.assertIsNone(perms, f"{name} was certified: {cert}")
            else:
                self.assertIn("reason", info)


if __name__ == "__main__":
    unittest.main()


class AxisFrame(unittest.TestCase):
    """The group permutes frame axes and may flip their signs."""

    @staticmethod
    def monomial(r, seed, noise=.02, n_gens=2):
        """A group of signed permutations of r axes, conjugated into a random basis and perturbed."""
        g = torch.Generator().manual_seed(seed)
        mats = [torch.eye(r, dtype=torch.float64)]
        for _ in range(n_gens):
            M = torch.zeros(r, r, dtype=torch.float64)
            perm = torch.randperm(r, generator=g)
            for j in range(r):
                M[perm[j], j] = 1.0 if torch.rand(1, generator=g) < .5 else -1.0
            mats.append(M)
        Q = orthogonalise(torch.randn(r, r, generator=g, dtype=torch.float64))
        exact = torch.stack([Q @ M @ Q.T for M in mats])
        noisy = torch.stack([orthogonalise(M + noise * torch.randn(r, r, generator=g, dtype=torch.float64) / r) for M in exact])
        return noisy, exact

    def test_monomial_group_found_and_exact(self):
        from permframe import act_signed, axis_maps, compose_prefix_signed, find_axis_frame
        noisy, exact = self.monomial(4, seed=11)
        P, info = find_axis_frame(noisy)
        self.assertIsNotNone(P, info)
        maps, cert = axis_maps(noisy, P)
        self.assertIsNotNone(maps, cert)
        perms, signs = maps
        L = 1 << 15
        word = torch.randint(0, len(noisy), (L,), generator=torch.Generator().manual_seed(12))
        pp, ss = compose_prefix_signed(perms[word].unsqueeze(0), signs[word].unsqueeze(0))
        s0 = torch.randn(4, generator=torch.Generator().manual_seed(13), dtype=torch.float64)
        s0 = s0 / s0.norm()
        truth, drift = s0.clone(), s0.clone()
        for t in range(L):
            truth = exact[word[t]] @ truth
            drift = noisy[word[t]] @ drift
            if t in (0, 1, 1023, L - 1):
                self.assertLess(float((act_signed(pp[0, t], ss[0, t], P, s0) - truth).norm()), .1, f"position {t}")
        self.assertGreater(float((drift - truth).norm()), .1, "the noisy float product should have drifted")

    def test_axis_frame_also_covers_standard_and_standard_plus_trivial(self):
        from permframe import axis_maps, find_axis_frame
        for name, extra in (("standard", False), ("standard plus trivial", True)):
            noisy = standard(5, GROUPS["a5"][1], .02, seed=14, extra_trivial=extra)[0]
            P, info = find_axis_frame(noisy)
            self.assertIsNotNone(P, f"{name}: {info}")
            maps, cert = axis_maps(noisy, P)
            self.assertIsNotNone(maps, f"{name}: {cert}")
            self.assertGreaterEqual(P.shape[1], P.shape[0], name)

    def test_axis_frame_refuses_the_negative_controls(self):
        from permframe import axis_maps, find_axis_frame
        g = torch.Generator().manual_seed(15)
        cases = {
            "random orthogonal": torch.stack([orthogonalise(torch.randn(4, 4, generator=g, dtype=torch.float64)) for _ in range(3)]),
            "irrational rotations": torch.stack([torch.linalg.matrix_exp(torch.tensor(
                [[0, a, 0, 0], [-a, 0, 0, 0], [0, 0, 0, b], [0, 0, -b, 0]], dtype=torch.float64))
                for a, b in ((0.0, 0.0), (2 ** .5, 3 ** .5), (5 ** .5, 7 ** .5))]),
        }
        for name, actions in cases.items():
            P, info = find_axis_frame(actions)
            if P is not None:
                maps, cert = axis_maps(actions, P)
                self.assertIsNone(maps, f"{name} was certified: {cert}")

    def test_large_alphabet_takes_the_capped_search_and_still_certifies(self):
        """Thirty near-identity distractor tokens: the depth-3 pool would be 2 million words; the capped one is bounded."""
        from permframe import axis_maps, certified_state_count, find_axis_frame
        noisy, exact = self.monomial(4, seed=31)
        g = torch.Generator().manual_seed(32)
        eye = torch.eye(4, dtype=torch.float64)
        distractors = torch.stack([orthogonalise(eye + .02 * torch.randn(4, 4, generator=g, dtype=torch.float64) / 4)
                                   for _ in range(30)])
        actions = torch.cat([noisy, distractors])
        P, info = find_axis_frame(actions)
        self.assertTrue(info.get("capped"))
        self.assertLessEqual(info["pool"], info["pool_cap"])
        self.assertIsNotNone(P, info)
        maps, cert = axis_maps(actions, P)
        self.assertIsNotNone(maps, cert)
        perms, signs = maps
        ident = torch.arange(P.shape[1])
        for k in range(len(noisy), len(actions)):
            self.assertTrue(torch.equal(perms[k], ident) and bool((signs[k] > 0).all()))
        self.assertEqual(certified_state_count(perms, signs), certified_state_count(perms[:len(noisy)], signs[:len(noisy)]))


class MonoidFrame(unittest.TestCase):
    """Non-invertible transitions."""

    @staticmethod
    def function_monoid(n=5, noise=.02, seed=21):
        """Maps on n one-hot states: two permutations and one reset onto state 0, in a rotated basis, perturbed."""
        g = torch.Generator().manual_seed(seed)
        tables = [list(range(n)),
                  [(i + 1) % n for i in range(n)],
                  [0, 2, 1] + list(range(3, n)),
                  [0] * n]
        mats = []
        for f in tables:
            M = torch.zeros(n, n, dtype=torch.float64)
            for j in range(n):
                M[f[j], j] = 1.0
            mats.append(M)
        Q = orthogonalise(torch.randn(n, n, generator=g, dtype=torch.float64))
        exact = torch.stack([Q @ M @ Q.T for M in mats])
        noisy = torch.stack([M + noise * torch.randn(n, n, generator=g, dtype=torch.float64) / n for M in exact])
        return noisy, exact, Q

    def test_reset_token_is_certified_as_a_function_and_composes_exactly(self):
        from permframe import (act_signed, axis_maps, certified_state_count, compose_prefix_signed, find_axis_frame,
                               invertible_mask)
        n = 5
        noisy, exact, Q = self.function_monoid(n)
        self.assertEqual(invertible_mask(noisy).tolist(), [True, True, True, False], "the reset must not look invertible")
        P, info = find_axis_frame(noisy)
        self.assertIsNotNone(P, info)
        self.assertIsNone(axis_maps(noisy, P)[0], "without allow_functions the reset must be refused")
        maps, cert = axis_maps(noisy, P, allow_functions=True)
        self.assertIsNotNone(maps, cert)
        self.assertEqual(cert["non_injective_tokens"], 1)
        perms, signs = maps
        self.assertEqual(int(torch.unique(perms[3]).numel()), 1, "the reset sends every axis to one axis")
        self.assertGreater(certified_state_count(perms, signs), n, "the certified object is a monoid, not a group")
        L = 1 << 14
        word = torch.randint(0, len(noisy), (L,), generator=torch.Generator().manual_seed(22))
        pp, ss = compose_prefix_signed(perms[word].unsqueeze(0), signs[word].unsqueeze(0))
        s0 = Q @ torch.eye(n, dtype=torch.float64)[:, 0]
        truth, drift = s0.clone(), s0.clone()
        for t in range(L):
            truth = exact[word[t]] @ truth
            drift = noisy[word[t]] @ drift
            if t in (0, 3, 255, L - 1):
                self.assertLess(float((act_signed(pp[0, t], ss[0, t], P, s0) - truth).norm()), .15, f"position {t}")
        self.assertGreater(float((drift - truth).norm()), 1e-3, "the noisy product should have drifted")

    def test_a_reset_is_not_linear_where_the_state_is_generic(self):
        """Why the monoid case needs one-hot-like states: in the standard representation the reset is the zero map."""
        n = 5
        ones = torch.ones(n, 1, dtype=torch.float64) / n ** .5
        U = torch.linalg.qr(torch.cat([ones, torch.randn(n, n - 1, generator=torch.Generator().manual_seed(24),
                                                         dtype=torch.float64)], 1))[0][:, 1:]
        reset = torch.zeros(n, n, dtype=torch.float64)
        reset[0] = 1.0
        self.assertLess((U.T @ reset @ U).abs().max().detach().item(), 1e-12,
                        "a constant map restricted to the sum-zero subspace is identically zero")
