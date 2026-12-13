"""The transport readout composes certified maps exactly, across chunk boundaries, and decodes by nearest prototype."""
import pathlib
import sys
import unittest

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from transport_readout import exact_states, prototypes, readout  # noqa: E402


class TransportReadout(unittest.TestCase):
    def test_exact_across_chunks_and_decoded(self):
        g = torch.Generator().manual_seed(0)
        m = 5
        perms = torch.tensor([[0, 1, 2, 3, 4], [1, 2, 0, 3, 4], [0, 1, 3, 4, 2], [0, 1, 2, 3, 4]])
        signs = torch.ones(4, m, dtype=torch.float64)
        P = torch.eye(m, dtype=torch.float64)
        s0 = torch.tensor([.1, .2, .3, .4, .5], dtype=torch.float64)

        def labels_of(ids):
            cur, out = list(range(m)), []
            for t in ids.tolist():
                pi = perms[t].tolist()
                cur = [pi[c] for c in cur]
                out.append(tuple(cur))
            return out
        train = torch.randint(0, 4, (64, 128), generator=g)
        lab = {}
        y = torch.tensor([[lab.setdefault(e, len(lab)) for e in labels_of(row)] for row in train])
        classes, protos = prototypes(exact_states(train, perms, signs, P, s0), y)
        test = torch.randint(0, 4, (1, 20_000), generator=g)
        truth = torch.tensor([[lab.get(e, -1) for e in labels_of(test[0])]])
        pred = readout(exact_states(test, perms, signs, P, s0, chunk=4096), classes, protos)
        self.assertEqual(len(classes), 60)
        self.assertTrue(torch.equal(pred, truth))


if __name__ == "__main__":
    unittest.main()


class PrototypesScatter(unittest.TestCase):
    def test_scatter_prototypes_equal_the_per_label_means(self):
        g = torch.Generator().manual_seed(3)
        states = torch.randn(7, 300, 4, generator=g, dtype=torch.float64)
        labels = torch.randint(0, 50, (7, 300), generator=g)
        classes, protos = prototypes(states, labels)
        y, s = labels.reshape(-1), states.reshape(-1, 4)
        reference = torch.stack([s[y == c].mean(0) for c in classes])
        self.assertTrue(torch.equal(classes, torch.unique(y)))
        self.assertLess((protos - reference).abs().max().detach().item(), 1e-12)
