"""Reference values, numerical derivatives, and causality for transformer operators."""

import unittest

import numpy as np

from veyra import tensor as t


T = t.Tensor


class TransformerTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(971)

    def check_gradient(self, fn, *arrays):
        args = [T(a, True) for a in arrays]
        coeff = T(self.rng.normal(size=fn(*args).shape))
        loss = t.sum(fn(*args) * coeff)
        gradients = t.gradients(loss, args)
        h = 1e-6
        for i, arg in enumerate(args):
            numerical = np.empty(arg.shape)
            for index in np.ndindex(arg.shape):
                delta = np.zeros(arg.shape)
                delta[index] = h
                plus, minus = args.copy(), args.copy()
                plus[i] = T(arg.data + delta)
                minus[i] = T(arg.data - delta)
                diff = fn(*plus).data - fn(*minus).data
                numerical[index] = (diff * coeff.data).sum() / (2 * h)
            np.testing.assert_allclose(gradients[i], numerical, atol=1e-7, rtol=1e-5)

    def test_embedding_repeated_ids_and_one_hot(self):
        ids = T([[2, 1], [2, 2]])
        weights = T(self.rng.normal(size=(3, 4)), True)
        out = t.embedding(weights, ids)
        self.assertEqual(out.shape, (2, 2, 4))
        np.testing.assert_array_equal(out.data, (t.one_hot(ids, 3) @ weights).data)
        np.testing.assert_array_equal(t.gradients(t.sum(out), [weights])[0],
                                      [[0] * 4, [1] * 4, [3] * 4])
        self.check_gradient(lambda w: t.embedding(w, ids), weights.data)
        self.check_gradient(lambda w: t.embedding(w, T(1)), weights.data)
        np.testing.assert_array_equal(t.one_hot(T(1), 3).data, [0, 1, 0])

    def test_sparse_loss_matches_dense_and_handles_large_logits(self):
        for shape in [(3,), (4, 3), (2, 4, 3)]:
            logits = T(self.rng.normal(size=shape), True)
            ids = T(self.rng.integers(3, size=shape[:-1]))
            sparse = t.token_loss(logits, ids)
            dense = t.cross_entropy(logits, t.one_hot(ids, 3))
            self.assertAlmostEqual(float(sparse.data), float(dense.data))
            np.testing.assert_allclose(t.gradients(sparse, [logits])[0],
                                       t.gradients(dense, [logits])[0])
            self.check_gradient(lambda x: t.token_loss(x, ids), logits.data)
        x = T([[1000, -1000], [-1000, 1000]], True)
        loss = t.token_loss(x, T([1, 1]))
        self.assertEqual(float(loss.data), 1000)
        np.testing.assert_array_equal(t.gradients(loss, [x])[0], [[0.5, -0.5], [0, 0]])

    def test_layer_norm_last_axis(self):
        x = self.rng.normal(size=(2, 3, 4))
        expected = (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-5)
        np.testing.assert_allclose(t.layer_norm(T(x)).data, expected)
        np.testing.assert_array_equal(t.layer_norm(T([[1, 1]])).data, [[0, 0]])
        self.check_gradient(t.layer_norm, x)
        self.check_gradient(t.layer_norm, np.array([1.0, 1.0]))
        self.check_gradient(t.layer_norm, np.array([2.0]))

    def test_attention_reference_and_gradients(self):
        q, k, v = self.rng.normal(size=(3, 2, 3, 4))
        for heads in (1, 2, 4):
            depth = q.shape[-1] // heads
            expected = np.empty_like(q)
            for batch in range(2):
                for time in range(3):
                    for head in range(heads):
                        span = slice(head * depth, (head + 1) * depth)
                        keys = k[batch, :time + 1, span]
                        values = v[batch, :time + 1, span]
                        scores = np.sum(keys * q[batch, time, span], axis=1) / np.sqrt(depth)
                        expected[batch, time, span] = np.average(values, axis=0, weights=np.exp(scores))
            def forward(a, b, c):
                return t.causal_attention(a, b, c, heads)
            np.testing.assert_allclose(forward(T(q), T(k), T(v)).data, expected, atol=1e-12)
            self.check_gradient(forward, q, k, v)

    def test_attention_no_future_information_or_gradients(self):
        q, k, v = [T(x, True) for x in self.rng.normal(size=(3, 1, 5, 4))]
        out = t.causal_attention(q, k, v, 2)
        updated = []
        for x in (q, k, v):
            raw = x.data.copy()
            raw[:, 3:] = 1e6
            updated.append(T(raw))
        changed = t.causal_attention(*updated, 2)
        np.testing.assert_array_equal(out.data[:, :3], changed.data[:, :3])
        for grad in t.gradients(t.sum(out[0, 2]), [q, k, v]):
            np.testing.assert_array_equal(grad[:, 3:], 0)

    def test_invalid_inputs_and_limits(self):
        x = T(np.ones((1, 3, 4)))
        matrix = T(np.ones((3, 4)))
        for bad in [T(-1), T(3), T(1.5), T(1, True)]:
            for operation in (lambda: t.one_hot(bad, 3), lambda: t.embedding(matrix, bad),
                              lambda: t.token_loss(T([1, 2, 3]), bad)):
                with self.assertRaises(ValueError):
                    operation()
        for bad in (0, -1, 3, 1.5, True):
            with self.assertRaises(ValueError):
                t.causal_attention(x, x, x, bad)
        long = T(np.zeros((1, 1001, 1)))
        for op in (
            lambda: t.one_hot(T(0), 0), lambda: t.one_hot(T(0), 2.5),
            lambda: t.embedding(x, T(0)), lambda: t.layer_norm(T(0)),
            lambda: t.token_loss(x, T([1, 2, 3])), lambda: t.token_loss(T(0), T(0)),
            lambda: t.causal_attention(matrix, matrix, matrix, 1),
            lambda: t.causal_attention(x, x, matrix, 1),
            lambda: t.causal_attention(long, long, long, 1),
            lambda: t.one_hot(T([0, 1]), 500001),
            lambda: t.embedding(T(np.zeros((1, 1001))), T(np.zeros(1000))),
        ):
            with self.assertRaises(ValueError):
                op()


if __name__ == "__main__":
    unittest.main()
