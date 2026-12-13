"""Regenerative scan: the exactness and certificate claims of tools/regenerative_eval.py, as tests."""
import pathlib
import sys
import unittest

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from regenerative_eval import leader_cluster, nearest, orthogonalise, regenerative_prefix, snap  # noqa: E402
from zoology.data.word_problems import build_group  # noqa: E402
from zoology.mixers.tally_orbit import prefix_operator_scan  # noqa: E402


def perm_matrix(p, dim=8):
    m = torch.eye(dim, dtype=torch.float64)
    m[:len(p), :len(p)] = 0
    for src, dst in enumerate(p):
        m[dst, src] = 1.0
    return m


def compose(left, right):
    return tuple(left[right[i]] for i in range(len(left)))


class Setting:
    def __init__(self, noise=0.02, seed=0):
        g = torch.Generator().manual_seed(seed)
        identity, gens, self.index = build_group("a5")
        self.table = [identity] + list(gens)
        R = orthogonalise(torch.randn(8, 8, generator=g, dtype=torch.float64)).double()
        exact = torch.stack([R @ perm_matrix(p) @ R.T for p in self.table])
        noisy = exact + noise * torch.randn(exact.shape, generator=g, dtype=torch.float64) / 8
        self.ops = orthogonalise(noisy)
        self.R, self.gen = R, g

    def words(self, n, L):
        return torch.randint(0, len(self.table), (n, L), generator=self.gen)

    def elements(self, word):
        out, state = [], self.table[0]
        for t in word.tolist():
            state = compose(self.table[t], state)
            out.append(self.index[state])
        return torch.tensor(out)

    def codebook(self, tau=0.5, cap=512):
        prefixes = prefix_operator_scan(self.ops[self.words(64, 128)])
        C = leader_cluster(prefixes.reshape(-1, 64), tau, cap)
        return orthogonalise(C.reshape(-1, 8, 8)), prefixes


def certificate(C):
    flat = C.reshape(len(C), -1)
    dist = torch.cdist(flat, flat) + 1e9 * torch.eye(len(C))
    margin = float(dist.min()) / 2
    closure = max(float(((C[i] @ C).reshape(len(C), -1) - flat[nearest((C[i] @ C).reshape(len(C), -1), flat)])
                        .norm(dim=-1).max()) for i in range(len(C)))
    return margin, closure


class Regenerative(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = Setting()
        cls.C, _ = cls.s.codebook()

    def test_plain_scan_drifts(self):
        s = self.s
        word = s.words(1, 1 << 15)
        plain = prefix_operator_scan(s.ops[word])[0]
        exact = torch.stack([s.R @ perm_matrix(p) @ s.R.T for p in sorted(s.index, key=s.index.get)]).float()
        truth = exact[s.elements(word[0])]
        self.assertGreater(float((plain[-1024:] - truth[-1024:]).norm(dim=(-2, -1)).max()), 0.5)

    def test_label_free_codebook_is_the_group_and_certified(self):
        margin, closure = certificate(self.C)
        self.assertEqual(len(self.C), 60)
        self.assertLess(closure, margin / 2)

    def test_regenerated_scan_is_exact_at_131072_positions(self):
        s, C = self.s, self.C
        flat = C.reshape(60, -1)

        short = s.words(64, 128)
        idx = nearest(prefix_operator_scan(s.ops[short]).reshape(-1, 64), flat)
        elem = torch.stack([s.elements(w) for w in short]).reshape(-1)
        mapping = torch.full((60,), -1, dtype=torch.long)
        mapping[elem] = idx
        self.assertEqual(int(torch.unique(mapping).numel()), 60)
        word = s.words(1, 1 << 17)
        P = regenerative_prefix(s.ops[word], C)[0]
        got = nearest(P.reshape(-1, 64), flat)
        self.assertTrue(torch.equal(got, mapping[s.elements(word[0])]))
        self.assertTrue(torch.equal(P, C[got]))

    def test_chunking_does_not_change_the_result(self):
        s, C = self.s, self.C
        word = s.words(1, 5000)
        whole = regenerative_prefix(s.ops[word], C)
        parts, carry = [], None
        for lo in range(0, 5000, 777):
            P = regenerative_prefix(s.ops[word[:, lo:lo + 777]], C)
            if carry is not None:
                P = snap(P @ carry.unsqueeze(1), C)
            carry = P[:, -1]
            parts.append(P)
        self.assertTrue(torch.equal(whole, torch.cat(parts, dim=1)))

    def test_certified_snapped_multiplication_is_associative(self):
        C = self.C
        flat = C.reshape(60, -1)
        table = torch.stack([nearest((C[i] @ C).reshape(60, -1), flat) for i in range(60)])
        left = table[table]
        right = table.gather(1, table.reshape(1, 60 * 60).expand(60, -1)).reshape(60, 60, 60)
        self.assertTrue(torch.equal(left, right))

    def test_non_group_codebook_fails_certificate(self):
        g = torch.Generator().manual_seed(3)
        C = orthogonalise(torch.randn(60, 8, 8, generator=g, dtype=torch.float64))
        margin, closure = certificate(C)
        self.assertGreaterEqual(closure, margin / 2)


if __name__ == "__main__":
    unittest.main()
