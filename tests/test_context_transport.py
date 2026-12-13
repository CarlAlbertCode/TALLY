"""Context-conditioned transport and the modifier task."""
import pathlib
import sys
import unittest

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from zoology.config import ModelConfig  # noqa: E402
from zoology.experiments.architectures import ARCHITECTURES  # noqa: E402
from zoology.model import LanguageModel  # noqa: E402


def build(arm, seed=0, vocab=64):
    torch.manual_seed(seed)
    cfg = ModelConfig(block_type="TransformerBlock", vocab_size=vocab, d_model=64, n_layers=2,
                      sequence_mixer=ARCHITECTURES[arm](64), max_position_embeddings=0, name=arm)
    return LanguageModel(cfg).cpu().eval(), cfg


class ContextTransport(unittest.TestCase):
    def test_every_position_is_an_enumerated_window(self):
        from permframe_certify import layer0_operators
        from restoration_eval import operators_and_start
        model, _ = build("orbit-gdp-nh4-ctx")
        f, ops, _, windows = layer0_operators(model, 5)
        self.assertEqual(len(windows), 5 + 25 + 125 + 625)
        lookup = {w: i for i, w in enumerate(windows)}
        seqs = torch.randint(0, 5, (4, 23), generator=torch.Generator().manual_seed(1))
        with torch.no_grad():
            block = model.backbone.layers[0]
            seq_ops, _ = operators_and_start(f, block.norm1(model.backbone.embeddings(seqs)))
        for b in range(4):
            for t in range(23):
                w = tuple(seqs[b, max(0, t - 3):t + 1].tolist())
                self.assertLess((seq_ops[b, t].double() - ops[lookup[w]]).abs().max().detach().item(), 1e-5)

    def test_quiet_start_with_context_is_the_identity_at_init(self):
        from permframe_certify import layer0_operators
        model, _ = build("orbit-gdp-nh4-ctx-qs")
        _, ops, _, _ = layer0_operators(model, 5)
        self.assertLess((ops - torch.eye(8, dtype=ops.dtype)).abs().max().detach().item(), 1e-5)

    def test_token_only_arms_are_unchanged(self):
        for arm in ("orbit-gdp-nh4", "orbit-gdp-nh4-qs"):
            self.assertNotIn("context_kernel", ARCHITECTURES[arm](64).kwargs)

    def test_exact_layer_keeps_the_window(self):
        from exact_finetune import build_exact
        from zoology.mixers.tally_exact import ExactOrbitField
        model, cfg = build("orbit-gdp-nh4-ctx-qs")
        exact = build_exact(cfg.model_dump(), "cpu")
        field = [m for m in exact.modules() if isinstance(m, ExactOrbitField)][0]
        self.assertEqual(field.context_kernel, 4)
        missing, unexpected = exact.load_state_dict(model.state_dict(), strict=False)
        self.assertEqual(unexpected, [])
        self.assertTrue(all(k.endswith(("subspace", "frame")) for k in missing), missing)


class ModifierTask(unittest.TestCase):
    def test_roles(self):
        from zoology.data.word_problems import build_group, build_modifier_problem, modifier_roles
        r = modifier_roles("a5m")
        self.assertEqual(r, {"noop": 0, "generators": [1, 2], "inv": 3, "skip": 4})
        d = build_modifier_problem(task="a5m", vocab_size=64, num_examples=400, input_seq_len=16, seed=3)
        _, _, index = build_group("a5")
        identity_label = index[tuple(range(5))]
        x, y = d.inputs, d.labels
        cancels = []
        for b in range(400):
            for t in range(2, 16):
                a, p, q = int(x[b, t]), int(x[b, t - 1]), int(x[b, t - 2])
                if a in r["generators"] and p == r["skip"]:
                    self.assertEqual(int(y[b, t]), int(y[b, t - 1]))
                if t >= 3 and a in r["generators"] and p == r["inv"] and q == a \
                        and int(x[b, t - 3]) not in (r["inv"], r["skip"]):
                    self.assertEqual(int(y[b, t]), int(y[b, t - 3]))
                    cancels.append(t)
                if a not in r["generators"]:
                    self.assertEqual(int(y[b, t]), int(y[b, t - 1]))
        self.assertTrue((y != identity_label).any())
        self.assertGreater(len(cancels), 20)

    def test_role_check(self):
        from permframe_certify import role_check
        windows = [(0,), (1,), (2,), (3,), (4,), (3, 1), (4, 1), (0, 2), (3, 2)]
        g1 = ([1, 2, 0], [1.0, 1.0, 1.0])
        g2 = ([0, 2, 1], [1.0, -1.0, 1.0])
        inv = lambda m: ([m[0].index(j) for j in range(3)], [m[1][m[0].index(j)] for j in range(3)])
        I = ([0, 1, 2], [1.0, 1.0, 1.0])
        right = [I, g1, g2, I, I, inv(g1), I, g2, inv(g2)]
        wrong = [I, g1, g2, I, I, g1, I, g2, inv(g2)]
        for maps, expect in ((right, 9), (wrong, 8)):
            perms = torch.tensor([m[0] for m in maps])
            signs = torch.tensor([m[1] for m in maps])
            self.assertEqual(role_check("a5m", windows, perms, signs), (expect, 9))


if __name__ == "__main__":
    unittest.main()
