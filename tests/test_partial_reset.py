"""A partial reset is in the transport's class: forgetting one component and keeping another, built by hand."""
import math
import pathlib
import sys
import unittest

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from zoology.data.word_problems import partial_table  # noqa: E402
from zoology.mixers.tally_orbit import householder_pair, prefix_affine_scan  # noqa: E402

DIM, COUNTER = 8, 6


def _pair(uu, vv):
    u = torch.zeros(1, DIM, dtype=torch.float64)
    v = torch.zeros(1, DIM, dtype=torch.float64)
    for i, x in uu:
        u[0, i] = x
    for i, x in vv:
        v[0, i] = x
    return householder_pair(u, v, beta=2.0)[0].double()


def construction():
    """States, and one affine map per token, of exactly the form the transport can produce."""
    points = torch.zeros(2 * COUNTER, DIM, dtype=torch.float64)
    for a in range(COUNTER):
        for b in range(2):
            points[a * 2 + b, 0] = math.cos(2 * math.pi * a / COUNTER)
            points[a * 2 + b, 1] = math.sin(2 * math.pi * a / COUNTER)
            points[a * 2 + b, 7] = b - 0.5
    theta = 2 * math.pi / COUNTER
    keep, no_offset = torch.ones(DIM, dtype=torch.float64), torch.zeros(DIM, dtype=torch.float64)
    clear_gate = torch.ones(DIM, dtype=torch.float64)
    clear_gate[7] = 0.0
    clear_offset = torch.zeros(DIM, dtype=torch.float64)
    clear_offset[7] = -0.5
    return points, [

        (_pair([(0, math.cos(theta / 2)), (1, math.sin(theta / 2))], [(0, 1.0)]), keep, no_offset),

        (_pair([(6, 1.0)], [(7, 1.0)]), keep, no_offset),
        (torch.eye(DIM, dtype=torch.float64), clear_gate, clear_offset),
    ]


class PartialReset(unittest.TestCase):
    def test_the_construction_realises_the_automaton_exactly(self):
        table = partial_table("z6b")
        points, maps = construction()
        for token, (Q, gate, offset) in enumerate(maps):
            got = ((gate.unsqueeze(-1) * Q) @ points.T).T + (1 - gate) * offset
            self.assertLess(float((got - points[table[token]]).norm(dim=-1).max()), 1e-12)

    def test_the_states_stay_apart(self):
        points, _ = construction()
        gaps = torch.cdist(points, points) + torch.eye(len(points), dtype=points.dtype) * 9
        self.assertGreater(float(gaps.min()), 0.5)

    def test_the_clearing_token_is_neither_a_permutation_nor_a_constant(self):
        table = partial_table("z6b")
        images = [len(set(table[t].tolist())) for t in range(len(table))]
        self.assertEqual(images[:2], [2 * COUNTER, 2 * COUNTER])
        self.assertEqual(images[2], COUNTER)

    def test_the_scan_composes_these_maps_in_order(self):
        points, maps = construction()
        tokens = torch.randint(0, 3, (2, 64), generator=torch.Generator().manual_seed(0))
        A = torch.stack([m[1].unsqueeze(-1) * m[0] for m in maps])
        b = torch.stack([(1 - m[1]) * m[2] for m in maps])
        prefix, offset = prefix_affine_scan(A[tokens], b[tokens])
        got = (prefix @ points[0]) + offset
        table = partial_table("z6b")
        for e in range(2):
            state = 0
            for t in range(64):
                state = int(table[tokens[e, t], state])
                self.assertLess(float((got[e, t] - points[state]).norm()), 1e-10)


if __name__ == "__main__":
    unittest.main()
