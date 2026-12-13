"""A transport that can forget: the affine scan, the reset task, and the gate (branch experiment)."""
import pathlib
import sys
import unittest

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))

from zoology.data.word_problems import build_group, build_reset_problem, reset_tokens  # noqa: E402
from zoology.experiments.architectures import ARCHITECTURES  # noqa: E402
from zoology.mixers.tally_orbit import OrbitField, prefix_affine_scan  # noqa: E402


class ResetTransport(unittest.TestCase):
    def test_affine_scan_matches_the_sequential_recurrence(self):
        torch.manual_seed(0)
        A = torch.randn(2, 16, 5, 5, dtype=torch.float64)
        b = torch.randn(2, 16, 5, dtype=torch.float64)
        s0 = torch.randn(5, dtype=torch.float64)
        P, q = prefix_affine_scan(A, b)
        got = (P @ s0) + q
        want = torch.zeros_like(got)
        for e in range(2):
            s = s0
            for t in range(16):
                s = A[e, t] @ s + b[e, t]
                want[e, t] = s
        self.assertTrue(torch.allclose(got, want, atol=1e-12))

    def test_a_reset_is_one_affine_map(self):
        """Gate 0 sends any state to the start; gate 1 keeps the rotation."""
        A = torch.stack([torch.eye(3, dtype=torch.float64) * 0, torch.eye(3, dtype=torch.float64)]).unsqueeze(0)
        s0 = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
        b = torch.stack([s0, torch.zeros(3, dtype=torch.float64)]).unsqueeze(0)
        P, q = prefix_affine_scan(A, b)
        self.assertTrue(torch.allclose((P @ s0 + q)[0, 0], s0))
        self.assertTrue(torch.allclose((P @ s0 + q)[0, 1], s0))

    def test_reset_task_labels_follow_the_reset(self):
        pr = build_reset_problem(task="a5r", vocab_size=64, num_examples=8, input_seq_len=256, seed=1)
        identity, gens, index = build_group("a5")
        n_rel = len(gens) + 1
        self.assertEqual(reset_tokens("a5r"), n_rel + 1)
        x, y = pr.inputs.numpy(), pr.labels.numpy()
        self.assertTrue((y[x == n_rel] == index[identity]).all())
        self.assertGreater((x == n_rel).sum(), 0)

    def test_the_gate_starts_near_keep_and_only_this_arm_has_it(self):
        field = [m for m in ARCHITECTURES["orbit-gdp-nh4-reset"](64).instantiate(d_model=64, layer_idx=0).modules()
                 if isinstance(m, OrbitField)][0]
        self.assertTrue(field.reset_gate)
        self.assertAlmostEqual(torch.sigmoid(field.gate_head.bias).detach().item(), 0.9526, places=3)
        plain = [m for m in ARCHITECTURES["orbit-gdp-nh4"](64).instantiate(d_model=64, layer_idx=0).modules()
                 if isinstance(m, OrbitField)][0]
        self.assertFalse(plain.reset_gate)
        self.assertNotIn("reset_gate", ARCHITECTURES["orbit-gdp-nh4"](64).kwargs)


if __name__ == "__main__":
    unittest.main()


class MonoidExecution(unittest.TestCase):
    def test_the_scan_composes_functions_in_the_right_order(self):
        from tools.monoid_eval import compose
        torch.manual_seed(0)
        k, L = 7, 32
        table = torch.stack([torch.randperm(k) for _ in range(3)] + [torch.zeros(k, dtype=torch.long)])
        tokens = torch.randint(0, 4, (2, L))
        got = compose(table, tokens)
        for e in range(2):
            for start in range(k):
                s = start
                for t in range(L):
                    s = int(table[tokens[e, t], s])
                    self.assertEqual(int(got[e, t, start]), s)
