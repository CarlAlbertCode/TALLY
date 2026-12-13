"""State collapse: the loss, where it applies, and that earlier arms are untouched."""
import pathlib
import sys
import unittest

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from zoology.config import ModelConfig  # noqa: E402
from zoology.experiments.architectures import ARCHITECTURES  # noqa: E402
from zoology.mixers.tally_orbit import OrbitField, prototype_collapse_loss  # noqa: E402
from zoology.model import LanguageModel  # noqa: E402

try:
    from zoology.experiments.architectures import attention  # noqa: F401
    HAVE_ATTENTION = True
except ImportError:
    HAVE_ATTENTION = False


class StateCollapse(unittest.TestCase):
    def test_loss_sees_the_spread_the_output_loss_cannot(self):
        g = torch.Generator().manual_seed(0)
        centres = torch.nn.functional.normalize(torch.randn(6, 8, generator=g), dim=-1)
        labels = torch.randint(0, 6, (4, 50), generator=g)
        exact = centres[labels]
        sloppy = torch.nn.functional.normalize(exact + .08 * torch.randn(4, 50, 8, generator=g), dim=-1)

        for s in (exact, sloppy):
            self.assertTrue(torch.equal(torch.cdist(s.reshape(-1, 8), centres).argmin(-1), labels.reshape(-1)))

        self.assertLess(float(prototype_collapse_loss(exact, labels, .1)), float(prototype_collapse_loss(sloppy, labels, .1)))

    def test_a_gradient_step_shrinks_the_within_label_spread(self):
        g = torch.Generator().manual_seed(1)
        labels = torch.randint(0, 5, (2, 64), generator=g)
        s = torch.randn(2, 64, 8, generator=g).requires_grad_(True)

        def spread(x):
            y = labels.reshape(-1)
            x = x.reshape(-1, 8)
            return sum(float(x[y == k].var(0).sum()) for k in range(5))

        before = spread(s.detach())
        prototype_collapse_loss(s, labels, .1).backward()
        with torch.no_grad():
            s -= .05 * s.grad
        self.assertLess(spread(s.detach()), before)

    def test_ignored_labels_and_constant_states(self):
        labels = torch.tensor([[0, 1, -100, 1]])
        s = torch.ones(1, 4, 8)
        loss = prototype_collapse_loss(s, labels, .1)
        self.assertAlmostEqual(loss.detach().item(), torch.log(torch.tensor(2.0)).item(), places=5)

    def test_only_layer_zero_asks_for_labels_and_only_this_arm(self):
        torch.manual_seed(0)
        cfg = ModelConfig(block_type="TransformerBlock", vocab_size=64, d_model=64, n_layers=2,
                          sequence_mixer=ARCHITECTURES["orbit-gdp-nh4-sc"](64), max_position_embeddings=0, name="sc")
        fields = [m for m in LanguageModel(cfg).modules() if isinstance(m, OrbitField)]
        self.assertEqual([getattr(f, "wants_state_targets", False) for f in fields], [True, False])
        self.assertTrue(hasattr(fields[0], "get_auxiliary_loss") and not hasattr(fields[1], "get_auxiliary_loss"))
        cfg = ModelConfig(block_type="TransformerBlock", vocab_size=64, d_model=64, n_layers=2,
                          sequence_mixer=ARCHITECTURES["orbit-gdp-nh4"](64), max_position_embeddings=0, name="std")
        for f in (m for m in LanguageModel(cfg).modules() if isinstance(m, OrbitField)):
            self.assertFalse(hasattr(f, "get_auxiliary_loss") or getattr(f, "wants_state_targets", False))
        for arm in ("orbit-gdp-nh4", "orbit-gdp-nh4-qs", "orbit-gdp-nh4-ctx"):
            self.assertNotIn("collapse_weight", ARCHITECTURES[arm](64).kwargs)


if __name__ == "__main__":
    unittest.main()


class TrainerIntegration(unittest.TestCase):
    @unittest.skipUnless(HAVE_ATTENTION, "needs the attention mixer (research repository)")
    def test_one_training_step_uses_the_collapse_loss(self):
        """Through zoology's own train_epoch, on CPU (attention inner): layer 0 receives the labels, adds its loss, and the loss reaches the operator head; the labels are cleared afterwards."""
        from zoology.experiments.architectures import attention, orbit
        from zoology.train import Trainer
        torch.manual_seed(0)
        mixer = orbit(attention, 8, collapse_weight=1.0)(64)
        cfg = ModelConfig(block_type="TransformerBlock", vocab_size=64, d_model=64, n_layers=2,
                          sequence_mixer=mixer, max_position_embeddings=0, name="sc-cpu")
        model = LanguageModel(cfg)
        field = [m for m in model.modules() if isinstance(m, OrbitField)][0]
        seen = []
        original = field._pop_collapse_loss

        def spy():
            out = original()
            seen.append(float(out))
            return out
        field.get_auxiliary_loss = spy
        x = torch.randint(0, 5, (4, 32))
        y = torch.randint(0, 6, (4, 32))
        trainer = Trainer.__new__(Trainer)
        trainer.model, trainer.device, trainer.input_type, trainer.loss_type = model, "cpu", "discrete", "ce"
        trainer.loss_fn = torch.nn.CrossEntropyLoss()
        trainer.optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        trainer.train_dataloader = [(x, y, None)]
        trainer.max_epochs = 1

        class _Log:
            def log(self, *_):
                pass
        trainer.logger = _Log()
        before = field.operator_head.weight.detach().clone()
        trainer.train_epoch(0)
        self.assertEqual(len(seen), 1)
        self.assertGreater(seen[0], 0.0)
        self.assertIsNone(field.current_targets)
        self.assertFalse(torch.equal(before, field.operator_head.weight.detach()))


def _cpu_step(mixer, x, y):
    """One step of zoology's own train_epoch on CPU; returns (model, auxiliary losses seen per asking module)."""
    from zoology.train import Trainer
    torch.manual_seed(0)
    cfg = ModelConfig(block_type="TransformerBlock", vocab_size=64, d_model=64, n_layers=2,
                      sequence_mixer=mixer, max_position_embeddings=0, name="cpu")
    model = LanguageModel(cfg)
    seen = []
    for m in model.modules():
        if hasattr(m, "get_auxiliary_loss"):
            original = m.get_auxiliary_loss

            def spy(original=original):
                out = original()
                seen.append(float(out))
                return out
            m.get_auxiliary_loss = spy
    trainer = Trainer.__new__(Trainer)
    trainer.model, trainer.device, trainer.input_type, trainer.loss_type = model, "cpu", "discrete", "ce"
    trainer.loss_fn = torch.nn.CrossEntropyLoss()
    trainer.optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    trainer.train_dataloader = [(x, y, None)]
    trainer.max_epochs = 1

    class _Log:
        def log(self, *_):
            pass
    trainer.logger = _Log()
    trainer.train_epoch(0)
    return model, seen


class MatchedControlAndSelfSupervised(unittest.TestCase):
    @unittest.skipUnless(HAVE_ATTENTION, "needs the attention mixer (research repository)")
    def test_control_puts_the_same_loss_on_the_baseline_layer0_output(self):
        from zoology.experiments.architectures import attention, collapse_probe
        from zoology.mixers.collapse_probe import CollapseProbe
        x, y = torch.randint(0, 5, (4, 32)), torch.randint(0, 6, (4, 32))
        model, seen = _cpu_step(collapse_probe(attention, 1.0)(64), x, y)
        probes = [m for m in model.modules() if isinstance(m, CollapseProbe)]
        self.assertEqual([getattr(p, "wants_state_targets", False) for p in probes], [True, False])
        self.assertEqual(len(seen), 1)
        self.assertGreater(seen[0], 0.0)
        self.assertIsNone(probes[0].current_targets)
        cfg = ARCHITECTURES["gated-deltaproduct-nh4-ev1-h4-sc"](64)
        self.assertEqual(cfg.name, "zoology.mixers.collapse_probe.CollapseProbe")
        self.assertEqual(cfg.kwargs["inner"], ARCHITECTURES["gated-deltaproduct-nh4-ev1-h4"](64).model_dump())

    @unittest.skipUnless(HAVE_ATTENTION, "needs the attention mixer (research repository)")
    def test_self_supervised_collapse_uses_the_models_own_predictions(self):
        from zoology.experiments.architectures import attention, orbit
        x, y = torch.randint(0, 5, (4, 32)), torch.randint(0, 6, (4, 32))
        model, seen = _cpu_step(orbit(attention, 8, collapse_weight=1.0, collapse_targets="predictions")(64), x, y)
        field = [m for m in model.modules() if isinstance(m, OrbitField)][0]
        self.assertTrue(getattr(field, "wants_prediction_targets", False))
        self.assertFalse(getattr(field, "wants_state_targets", False))
        self.assertEqual(len(seen), 1)
        self.assertGreater(seen[0], 0.0)
        self.assertIsNone(field.current_targets)

    @unittest.skipUnless(HAVE_ATTENTION, "needs the attention mixer (research repository)")
    def test_confidence_gate_drops_unconfident_answers(self):
        from zoology.experiments.architectures import attention, orbit
        x, y = torch.randint(0, 5, (4, 32)), torch.randint(0, 6, (4, 32))
        _, gated = _cpu_step(orbit(attention, 8, collapse_weight=1.0, collapse_targets="predictions",
                                   collapse_confidence=0.9)(64), x, y)
        _, open_ = _cpu_step(orbit(attention, 8, collapse_weight=1.0, collapse_targets="predictions",
                                   collapse_confidence=1e-6)(64), x, y)
        self.assertEqual(gated, [0.0])
        self.assertGreater(open_[0], 0.0)

    @unittest.skipUnless(HAVE_ATTENTION, "needs the attention mixer (research repository)")
    def test_late_start_waits(self):
        from zoology.experiments.architectures import attention, orbit
        x, y = torch.randint(0, 5, (4, 32)), torch.randint(0, 6, (4, 32))
        _, late = _cpu_step(orbit(attention, 8, collapse_weight=1.0, collapse_targets="predictions",
                                  collapse_start_step=1)(64), x, y)
        self.assertEqual(late, [0.0])

    def test_self_supervised_variants_differ_only_in_their_gate(self):
        base = ARCHITECTURES["orbit-gdp-nh4-ssc"](64).kwargs
        self.assertNotIn("collapse_confidence", base)
        self.assertNotIn("collapse_start_step", base)
        conf = ARCHITECTURES["orbit-gdp-nh4-ssc-conf"](64).kwargs
        late = ARCHITECTURES["orbit-gdp-nh4-ssc-late"](64).kwargs
        self.assertEqual({k: v for k, v in conf.items() if k != "collapse_confidence"}, base)
        self.assertEqual({k: v for k, v in late.items() if k != "collapse_start_step"}, base)
        self.assertEqual((conf["collapse_confidence"], late["collapse_start_step"]), (0.9, 939))

    def test_label_arm_config_unchanged(self):
        self.assertNotIn("collapse_targets", ARCHITECTURES["orbit-gdp-nh4-sc"](64).kwargs)
        self.assertEqual(ARCHITECTURES["orbit-gdp-nh4-ssc"](64).kwargs["collapse_targets"], "predictions")
