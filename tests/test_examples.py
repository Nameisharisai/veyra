"""Exercise the published programs and independently check their fitted models."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from veyra import VeyraError, run
from veyra.storage import load_parameters, save_parameters


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def execute(name, **options):
    path = EXAMPLES / name
    output = []
    params = run(path.read_text(encoding="utf-8"), str(path), output=output.append, **options)
    return params, output


class ExampleTests(unittest.TestCase):
    def test_scalar_and_vector_gradients(self):
        _, lines = execute("hello.vey")
        self.assertIn("Hello, Veyra!", lines)
        self.assertEqual(float(lines[1].split()[-1]), 6)
        # The Veyra program also asserts every component of the vector gradient.

    def test_linear_extrapolation(self):
        p, _ = execute("linear.vey")
        self.assertAlmostEqual(float(p["slope"]), 3)
        self.assertAlmostEqual(float(p["intercept"]), -1)
        self.assertAlmostEqual(float(-10 * p["slope"] + p["intercept"]), -31)

    def test_xor_model_learns_both_classes(self):
        x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        for seed in (0, 47):
            with self.subTest(seed=seed):
                p, _ = execute("xor.vey", seed=seed)
                p = {name: np.asarray(value) for name, value in p.items()}
                hidden = np.tanh(x @ p["w1"] + p["b1"])
                scores = hidden @ p["w2"] + p["b2"]
                np.testing.assert_array_equal(np.argmax(scores, axis=1), [0, 1, 1, 0])
                margins = np.abs(scores[:, 0] - scores[:, 1])
                loss = np.logaddexp(0, -margins).mean()
                self.assertLess(loss, 0.04)

    def test_bias_broadcasts_across_batch(self):
        _, lines = execute("broadcast.vey")
        self.assertEqual(lines, [
            "Input shape [2, 3]",
            "Bias shape [3]",
            "Output shape [2, 3]",
            "Broadcast check passed",
        ])

    def test_prediction_uses_saved_weights(self):
        _, untrained = execute("predict.vey")
        self.assertAlmostEqual(float(untrained[0].split()[-1]), 0.5)
        params, _ = execute("xor.vey")
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "weights.json"
            save_parameters(checkpoint, params)
            restored, lines = execute("predict.vey", parameters=load_parameters(checkpoint))
        self.assertEqual(restored, params)
        self.assertGreater(float(lines[0].split()[-1]), 0.95)
        self.assertEqual(lines[-1], "Class 1")

    def test_spiral_generalizes_to_fresh_coordinates(self):
        weights, lines = execute("spiral.vey")
        self.assertGreater(float(lines[-1].split()[-1]), 90)

        # Recheck independently with random radii and shuffled class order.
        rng = np.random.default_rng(804)
        classes = rng.integers(0, 3, size=600)
        t = rng.uniform(size=600)
        radius = 0.1 + 0.9 * t
        angle = 5 * t + classes * (2 * np.pi / 3) + rng.normal(0, 0.18, size=600)
        x = np.column_stack((radius * np.cos(angle), radius * np.sin(angle)))
        x += rng.normal(0, 0.01, size=x.shape)
        for layer in (1, 2, 3):
            x = np.einsum("ij,jk->ik", x, weights[f"w{layer}"]) + weights[f"b{layer}"]
            if layer < 3:
                x = np.tanh(x)
        self.assertGreater(np.mean(x.argmax(axis=1) == classes), 0.90)

    def test_sensor_data_is_opt_in_and_relative_to_script(self):
        with self.assertRaises(VeyraError):
            execute("sensors.vey")
        _, lines = execute("sensors.vey", allow_read=True)
        self.assertEqual(len(lines), 2)
        self.assertEqual(float(lines[0].split()[-1]), 108)
        self.assertEqual(float(lines[1].split()[-1]), 1)


if __name__ == "__main__":
    unittest.main()
