"""Structural guarantees of the orbit field."""
import unittest

import torch

from zoology.mixers.tally_orbit import (
    OrbitField,
    householder_pair,
    orbit_step,
    prefix_operator_scan,
)


class OrbitFieldTests(unittest.TestCase):
    def test_operator_is_exactly_orthogonal_and_is_a_rotation(self):
        torch.manual_seed(0)
        u, v = torch.randn(2, 32, 8), torch.randn(2, 32, 8)
        q = householder_pair(u, v)
        eye = torch.eye(8).expand_as(q)
        self.assertLess((q @ q.transpose(-1, -2) - eye).abs().max().item(), 1e-5)
        self.assertTrue(torch.allclose(
            torch.linalg.det(q), torch.ones(q.shape[:-2]), atol=1e-4))

    def test_prefix_scan_matches_the_sequential_product(self):
        torch.manual_seed(1)
        q = householder_pair(torch.randn(2, 48, 6), torch.randn(2, 48, 6))
        prefix = prefix_operator_scan(q)
        running = torch.eye(6).expand(2, 6, 6).clone()
        for step in range(q.shape[1]):
            running = q[:, step] @ running
            self.assertLess((prefix[:, step] - running).abs().max().item(), 1e-4)

    def test_state_norm_is_preserved_at_every_step(self):
        torch.manual_seed(2)
        q = householder_pair(torch.randn(1, 256, 8), torch.randn(1, 256, 8))
        start = torch.randn(8)
        start = start / start.norm()
        states = prefix_operator_scan(q) @ start
        self.assertLess((states.norm(dim=-1) - 1.0).abs().max().item(), 1e-4)

    def test_recurrent_step_matches_the_parallel_scan(self):
        """The O(d) matrix-free path must equal the O(d^2) training path."""
        torch.manual_seed(4)
        v1, v2 = torch.randn(3, 128, 8), torch.randn(3, 128, 8)
        start = torch.randn(8)
        start = start / start.norm()
        parallel = prefix_operator_scan(householder_pair(v1, v2)) @ start
        state = start.expand(3, 8).clone()
        for step in range(v1.shape[1]):
            state = orbit_step(state, v1[:, step], v2[:, step])
            self.assertLess((parallel[:, step] - state).abs().max().item(), 1e-4)

    def test_transition_is_rank_two(self):
        """Q - I has rank at most 2: the update rotates one plane and fixes the rest."""
        torch.manual_seed(5)
        for dim in (4, 8, 16):
            q = householder_pair(torch.randn(dim), torch.randn(dim))
            rank = torch.linalg.matrix_rank(q - torch.eye(dim), atol=1e-5).item()
            self.assertLessEqual(rank, 2)

    def test_rejects_a_dimension_too_small_to_hold_non_commuting_rotations(self):
        inner = {"name": "zoology.mixers.slide_attn.SlidingAttn",
                 "kwargs": {"block_size": 8, "dropout": 0.0}}
        with self.assertRaises(ValueError):
            OrbitField(d_model=64, inner=inner, dim=2)

    def test_forward_is_causal(self):
        torch.manual_seed(3)
        inner = {"name": "zoology.mixers.slide_attn.SlidingAttn",
                 "kwargs": {"block_size": 8, "dropout": 0.0}}
        field = OrbitField(d_model=32, inner=inner, dim=8).eval()
        base = torch.randn(2, 40, 32)
        changed = base.clone()
        changed[:, 17:] = torch.randn_like(changed[:, 17:])
        with torch.no_grad():
            first, second = field(base), field(changed)
        self.assertLess((first[:, :17] - second[:, :17]).abs().max().item(), 1e-5)


if __name__ == "__main__":
    unittest.main()
