"""Every reported arm builds exactly its pinned configuration."""
import json
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from zoology.experiments.architectures import ARCHITECTURES


class ArmRegistry(unittest.TestCase):
    def test_every_reported_arm_matches_the_original_configuration(self):
        original = json.loads((ROOT / "tests/fixtures/arm_configs_original.json").read_text())
        self.assertEqual(sorted(original), sorted(ARCHITECTURES))
        for arm, recorded in original.items():
            with self.subTest(arm=arm):
                self.assertEqual(ARCHITECTURES[arm](64).model_dump(mode="json"), recorded)


if __name__ == "__main__":
    unittest.main()
