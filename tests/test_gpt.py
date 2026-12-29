"""Integration checks for the million-parameter Veyra character decoder."""

import unittest
from pathlib import Path

import numpy as np

from veyra import run


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
TRAIN_PATH = EXAMPLES / "gpt.vey"
TRAIN = TRAIN_PATH.read_text(encoding="utf-8")
GENERATE = (EXAMPLES / "generate.vey").read_text(encoding="utf-8")
MODEL = TRAIN.split("# Reserve the last paragraph")[0]


class GPTTests(unittest.TestCase):
    def test_training_and_generation_share_a_causal_model(self):
        self.assertTrue(GENERATE.startswith(MODEL))
        # Perturb only future tokens. Earlier logits must remain unchanged.
        probe = """
        let a = reshape(encode("at dawn the wind", alphabet), 1, context)
        let b = reshape(encode("at dawn the boat", alphabet), 1, context)
        let p = forward(a)
        let q = forward(b)
        for i in 0..12 {
            assert(mse(p[0, i], q[0, i]) < 1e-20)
        }
        assert(mse(p[0, 15], q[0, 15]) > 1e-8)
        """
        weights = run(MODEL + probe)
        self.assertEqual(sum(np.size(w) for w in weights.values()), 1_000_000)

    def test_two_adam_steps_and_generation(self):
        # Shorten only the loop bounds while exercising the real model sizes.
        self.assertIn("let steps = 240", TRAIN)
        logs = []
        model = run(TRAIN.replace("let steps = 240", "let steps = 2"),
                    str(TRAIN_PATH), allow_read=True, output=logs.append)
        self.assertLess(float(logs[-1].split()[-1]), float(logs[0].split()[-1]))
        output = []
        run(GENERATE.replace("let count = 160", "let count = 4"),
            parameters=model, output=output.append)
        self.assertEqual(len(output), 1)
        self.assertTrue(output[0].startswith("at dawn the wind"))
        self.assertEqual(len(output[0]), 20)

    def test_validation_paragraph_is_separate(self):
        text = (EXAMPLES / "corpus.txt").read_text(encoding="utf-8")
        train, valid = text.rsplit("\n\n", 1)
        self.assertEqual(len(valid), 257)
        self.assertTrue(set(train.splitlines()).isdisjoint(valid.splitlines()))


if __name__ == "__main__":
    unittest.main()
