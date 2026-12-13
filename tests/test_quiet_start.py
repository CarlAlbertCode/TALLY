"""Quiet start: every token's transport operator is the identity at initialisation, after the model's own global weight init, and one gradient step breaks the tie."""
import pathlib
import sys
import unittest

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from zoology.config import ModelConfig  # noqa: E402
from zoology.experiments.architectures import ARCHITECTURES  # noqa: E402
from zoology.mixers.tally_orbit import OrbitField, householder_pair  # noqa: E402
from zoology.model import LanguageModel  # noqa: E402


def build(arm, seed=0, vocab=256):
    torch.manual_seed(seed)
    cfg = ModelConfig(block_type="TransformerBlock", vocab_size=vocab, d_model=64, n_layers=2,
                      sequence_mixer=ARCHITECTURES[arm](64), max_position_embeddings=0, name=arm)
    return LanguageModel(cfg).cpu()


def token_operators(model, n_tokens):
    block = model.backbone.layers[0]
    f = next(m for m in block.modules() if isinstance(m, OrbitField))
    ids = torch.arange(n_tokens).unsqueeze(0)
    z = f.input_norm(block.norm1(model.backbone.embeddings(ids)))
    u, v = f.operator_head(z).float().chunk(2, dim=-1)
    return f, householder_pair(u, v)[0]


class QuietStart(unittest.TestCase):
    def test_every_token_is_the_identity_at_init(self):
        model = build("orbit-gdp-nh4-qs")
        _, ops = token_operators(model, 256)
        self.assertLess((ops - torch.eye(8)).abs().max().detach().item(), 1e-5)

    def test_the_standard_arm_is_not(self):
        model = build("orbit-gdp-nh4")
        _, ops = token_operators(model, 256)
        self.assertGreater((ops - torch.eye(8)).abs().max().detach().item(), .5)

    def test_one_gradient_step_breaks_the_tie(self):
        model = build("orbit-gdp-nh4-qs")
        f, ops = token_operators(model, 16)
        target = torch.linalg.matrix_exp(torch.triu(torch.randn(8, 8), 1) - torch.triu(torch.randn(8, 8), 1).T)
        loss = ((ops[3] - target) ** 2).sum()
        loss.backward()
        opt = torch.optim.Adam(f.operator_head.parameters(), lr=1e-3)
        opt.step()
        _, after = token_operators(model, 16)
        self.assertGreater((after[3] - torch.eye(8)).abs().max().detach().item(), 1e-3)

    def test_earlier_arm_configs_carry_no_new_key(self):
        for arm in ("orbit-gdp-nh4", "orbit-gdp-nh4-d16", "orbit-gdp-nh4-b1p99"):
            self.assertNotIn("quiet_start", ARCHITECTURES[arm](64).kwargs)


if __name__ == "__main__":
    unittest.main()
