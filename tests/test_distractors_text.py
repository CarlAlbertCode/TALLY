"""Group tokens embedded in natural text: labels follow the group tokens only, and the text is read in order."""
import os
import pathlib
import sys
import tempfile
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from zoology.data.word_problems import build_distractor_problem, build_group, distractor_tokens  # noqa: E402


class TextDistractors(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.NamedTemporaryFile(delete=False)
        self.text = (b"The quick brown fox jumps over the lazy dog. " * 400)
        self.tmp.write(self.text)
        self.tmp.close()
        os.environ["TALLY_TEXT_BYTES"] = self.tmp.name

    def tearDown(self):
        os.unlink(self.tmp.name)

    def test_text_is_read_in_order_and_labels_ignore_it(self):
        pr = build_distractor_problem(task="a5t256", vocab_size=512, num_examples=4, input_seq_len=256, seed=1)
        x, y = pr.inputs.numpy(), pr.labels.numpy()
        n_rel = len(build_group("a5")[1]) + 1
        self.assertEqual(distractor_tokens("a5t256"), n_rel + 256)
        for row in x:
            text = bytes((row[row >= n_rel] - n_rel).tolist())
            self.assertIn(text, self.text)
        same = build_distractor_problem(task="a5d200", vocab_size=512, num_examples=4, input_seq_len=256, seed=1)
        rel = x < n_rel
        self.assertTrue(np.array_equal(rel, same.inputs.numpy() < n_rel))
        self.assertTrue(np.array_equal(x[rel], same.inputs.numpy()[rel]))
        self.assertTrue(np.array_equal(y, same.labels.numpy()))

    def test_uniform_task_unchanged(self):
        pr = build_distractor_problem(task="a5d200", vocab_size=256, num_examples=2, input_seq_len=64, seed=3)
        self.assertEqual(int(pr.inputs.max()) < 3 + 200, True)


if __name__ == "__main__":
    unittest.main()
