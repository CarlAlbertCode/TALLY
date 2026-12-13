"""Whole-model causality for every reported arm: changing token t never changes an earlier output."""
import pathlib
import sys
import unittest

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from zoology.config import ModelConfig
from zoology.experiments import iclr_protocol as P
from zoology.experiments.architectures import ARCHITECTURES
from zoology.model import LanguageModel

ARMS = ("orbit-gdp-nh4", "gated-deltaproduct-nh4-ev1-h4", "orbit-gdp-nh4-frozen",
        "orbit-gdp-nh4-b1p99", "orbit-gdp-nh4-dense", "orbit-gdp-nh4-1refl", "lstm-h80")
VOCAB, L, T = 64, 96, 57


@unittest.skipUnless(torch.cuda.is_available(), "FLA DeltaProduct kernels need CUDA")
class ArmCausality(unittest.TestCase):
    def check(self, arm):
        torch.manual_seed(0)
        model = LanguageModel(ModelConfig(
            block_type="TransformerBlock", vocab_size=VOCAB, d_model=P.D_MODEL, n_layers=P.N_LAYERS,
            sequence_mixer=ARCHITECTURES[arm](P.D_MODEL), max_position_embeddings=0, name=arm)).cuda().eval()
        with torch.no_grad():
            for p in model.parameters():
                p.add_(0.05 * torch.randn_like(p))
        x = torch.randint(1, VOCAB, (3, L), device="cuda")
        y = x.clone()
        y[:, T] = (x[:, T] + 7) % VOCAB
        with torch.no_grad():
            a, b = model(x).float(), model(y).float()
        past = (a[:, :T] - b[:, :T]).abs().max().item()
        here = (a[:, T:] - b[:, T:]).abs().max().item()
        self.assertLess(past, 1e-5, f"{arm}: output before position {T} changed by {past:.3g} -- future leak")
        self.assertGreater(here, 1e-4, f"{arm}: output from position {T} did not respond to the input")

    def test_orbit(self):              self.check("orbit-gdp-nh4")
    def test_baseline(self):           self.check("gated-deltaproduct-nh4-ev1-h4")
    def test_frozen(self):             self.check("orbit-gdp-nh4-frozen")
    def test_exactness_control(self):  self.check("orbit-gdp-nh4-b1p99")
    def test_dense_control(self):      self.check("orbit-gdp-nh4-dense")
    def test_single_reflection(self):  self.check("orbit-gdp-nh4-1refl")
    def test_lstm_reference(self):     self.check("lstm-h80")


if __name__ == "__main__":
    unittest.main()
