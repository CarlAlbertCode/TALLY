"""The proof's transition tables reproduce the data generators' labels exactly (group, distractor, product tasks)."""
import pathlib
import sys
import unittest

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from prove_all_lengths import state_key, task_transitions, validate_signed_maps  # noqa: E402
from regenerative_eval import make_problem, task_vocab  # noqa: E402


class TaskTransitions(unittest.TestCase):
    def test_nearby_states_are_not_merged(self):
        a = torch.tensor([0.1, 0.1 + 1e-11], dtype=torch.float64)
        self.assertNotEqual(state_key(a), state_key(a.flip(0)))

    def test_invalid_maps_are_rejected(self):
        with self.assertRaises(ValueError):
            validate_signed_maps(torch.tensor([[0, 0]]), torch.ones(1, 2))
        with self.assertRaises(ValueError):
            validate_signed_maps(torch.tensor([[0, 1]]), torch.tensor([[1., 0.]]))
        validate_signed_maps(torch.tensor([[1, 0]]), torch.tensor([[-1., 1.]]))

    def test_tables_reproduce_the_labels(self):
        for task in ("a5", "s5", "a5d200", "a5xa5", "a5xz7"):
            T, e = task_transitions(task)
            pr = make_problem(task, task_vocab(task), 16, 200, 7)
            for b in range(16):
                s = e
                for t in range(200):
                    s = int(T[int(pr.inputs[b, t]), s])
                    self.assertEqual(s, int(pr.labels[b, t]), f"{task} example {b} position {t}")


if __name__ == "__main__":
    unittest.main()
