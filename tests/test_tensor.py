"""Independent numerical checks of Veyra's differentiation rules."""

import unittest

import numpy as np

from veyra import tensor as t

T = t.Tensor


class TensorTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(113)

    def check_derivative(self, function, *values):
        """Compare a full reverse pass against central differences at every input."""
        args = [T(x, True) for x in values]
        actual = t.gradients(function(*args), args)
        h = 1e-6
        for i, arg in enumerate(args):
            expected = np.zeros(arg.shape)
            for index in np.ndindex(arg.shape):
                delta = np.zeros(arg.shape)
                delta[index] = h
                plus = args.copy()
                minus = args.copy()
                plus[i] = T(arg.data + delta)
                minus[i] = T(arg.data - delta)
                expected[index] = (function(*plus).data - function(*minus).data) / (2 * h)
            self.assertIsInstance(actual[i], np.ndarray)
            self.assertEqual(actual[i].shape, arg.shape)
            np.testing.assert_allclose(actual[i], expected, atol=3e-7, rtol=3e-5)

    def test_values_are_finite_float64_and_read_only(self):
        raw = np.array([1, 2], dtype=np.int32)
        x = T(raw)
        self.assertEqual(x.data.dtype, np.float64)
        raw[0] = 5
        np.testing.assert_array_equal(x.data, [1, 2])
        with self.assertRaises(ValueError):
            x.data[0] = 5
        for value in (np.nan, np.inf, -np.inf, ["1"], [], 1j):
            with self.subTest(value=value), self.assertRaises(ValueError):
                T(value)

    def test_broadcasts_and_scalar_arithmetic(self):
        def f(a, b, c):
            return t.mean(((a * b + c) / (b - 0.1)) ** c)
        self.check_derivative(f, self.rng.uniform(1, 2, (2, 1, 3)), [[0.4], [0.7]], 1.3)
        self.check_derivative(lambda x, y: t.sum(x % y), [1.23, -1.25, 4.3], 0.7)

    def test_matmul_vector_matrix_and_batch(self):
        pairs = [
            ((3,), (3,)), ((3,), (3, 2)), ((2, 3), (3,)),
            ((2, 3), (3, 2)), ((3,), (2, 3, 2)), ((2, 2, 3), (3,)),
            ((2, 1, 2, 3), (1, 2, 3, 2)), ((2, 3), (2, 3, 1)),
        ]
        for left, right in pairs:
            with self.subTest(left=left, right=right):
                a, b = self.rng.normal(size=left), self.rng.normal(size=right)
                np.testing.assert_allclose((T(a) @ T(b)).data, a @ b)
                self.check_derivative(lambda x, y: t.sum((x @ y) ** 2), a, b)

    def test_blas_products_are_checked_by_value(self):
        # Some BLAS versions set a divide-by-zero flag on this finite product.
        x = T(self.rng.normal(size=(192, 2)), True)
        y = T(self.rng.normal(size=(2, 16)), True)
        z = x @ y
        np.testing.assert_allclose(z.data, np.einsum("ij,jk->ik", x.data, y.data))
        dx, dy = t.gradients(t.sum(z), [x, y])
        np.testing.assert_allclose(dx, np.broadcast_to(y.data.sum(axis=1), x.shape))
        np.testing.assert_allclose(dy, np.broadcast_to(x.data.sum(axis=0)[:, None], y.shape))
        with self.assertRaisesRegex(ValueError, "non-finite"):
            T([[1e308]]) @ T([[10]])
        with self.assertRaisesRegex(ValueError, "non-finite"):
            # The forward result is finite, but d/dw is too large to represent.
            w = T([[0]], True)
            t.gradients(t.sum(T([[1e308]]) @ w) * 10, [w])

    def test_batched_gradients_avoid_oversized_temporaries(self):
        # Each uncontracted gradient would have 2 * 64 * 128 * 64 elements.
        x = T(np.ones((2, 1, 128, 64)), True)
        y = T(np.ones((1, 64, 64, 1)), True)
        dx, dy = t.gradients(t.sum(x @ y), [x, y])
        np.testing.assert_array_equal(dx, np.full(x.shape, 64))
        np.testing.assert_array_equal(dy, np.full(y.shape, 2 * 128))
        dx, dy = t.gradients(t.sum(t.transpose(y) @ t.transpose(x)), [x, y])
        np.testing.assert_array_equal(dx, np.full(x.shape, 64))
        np.testing.assert_array_equal(dy, np.full(y.shape, 2 * 128))

    def test_elementwise(self):
        for fn in (t.log, t.sqrt, t.exp, t.abs, t.tanh, t.sigmoid, t.relu, t.sin, t.cos):
            with self.subTest(fn=fn.__name__):
                values = [0.2, 0.8, 3] if fn in (t.log, t.sqrt) else [-1.3, -0.1, 0.7]
                self.check_derivative(lambda x: t.sum(-fn(+x)), values)
        x = T(0, True)
        self.assertEqual(t.gradients(t.abs(x) + t.relu(x), [x])[0], 0)

    def test_repeated_index_slicing_stack_and_views(self):
        def f(x):
            y = t.transpose(t.reshape(x, (2, 3)))
            z = t.stack([y[:, 1], y[:, 1], y[:, 0]])
            return t.sum(z ** 2) + z[-1, 1] + z[1][0]
        self.check_derivative(f, np.arange(6))

    def test_concat_and_repeated_operands(self):
        x = T([1, 2], True)
        joined = t.concat(x, x)
        np.testing.assert_array_equal(joined.data, [1, 2, 1, 2])
        np.testing.assert_array_equal(t.gradients(t.sum(joined), [x])[0], [2, 2])
        def f(a, b):
            return t.sum(t.concat(a, b) ** 2)
        self.check_derivative(f, self.rng.normal(size=(2, 2, 3)), self.rng.normal(size=(1, 2, 3)))
        for a, b in ((x, T(2)), (T(1), x), (x, T([[1, 2]])), (T([[1]]), T([[1, 2]]))):
            with self.assertRaisesRegex(ValueError, "concat"):
                t.concat(a, b)
        wide = T(np.zeros((501, 1000)))
        with self.assertRaisesRegex(ValueError, "limit"):
            t.concat(wide, wide)

    def test_stack_evaluates_lazily_until_size_error(self):
        def rows():
            large = T(np.zeros((501, 1000)))
            yield large
            yield large
            self.fail("continued evaluating oversized tensor literal")
        with self.assertRaisesRegex(ValueError, "limit"):
            t.stack(rows())

    def test_reductions(self):
        x = self.rng.normal(size=(2, 3, 2))
        self.check_derivative(lambda a: t.sum(t.mean(a, -2) ** 2), x)
        self.check_derivative(lambda a: t.mean(t.sum(a, 0) ** 2), x)
        self.check_derivative(lambda a: t.mean(a) + t.sum(a), 0.5)

    def test_softmax_and_cross_entropy(self):
        scores = self.rng.normal(size=(2, 2, 3))
        weights = T(self.rng.normal(size=scores.shape))
        targets = T(np.eye(3)[[[0, 2], [1, 2]]])
        self.check_derivative(lambda x: t.sum(t.softmax(x) * weights), scores)
        self.check_derivative(lambda x: t.cross_entropy(x, targets), scores)
        self.check_derivative(lambda x: t.cross_entropy(x, T([0.3, 0.7])), [0.2, 0.9])

    def test_stable_extreme_logits(self):
        x = T([-1000, 1000], True)
        np.testing.assert_array_equal(t.sigmoid(x).data, [0, 1])
        np.testing.assert_array_equal(t.softmax(x).data, [0, 1])
        loss = t.cross_entropy(x, T([1, 0]))
        self.assertEqual(loss.data, 2000)
        np.testing.assert_array_equal(t.gradients(loss, [x])[0], [-1, 1])

    def test_reverse_pass_is_reusable_and_accumulates_dag_edges(self):
        x, y = T(2, True), T([0, 1], True)
        a = x * x
        loss = a * a + a + x
        self.assertEqual(t.leaves(loss), [x])
        self.assertEqual(t.leaves(T(1)), [])
        self.assertEqual(len(t.graph(loss)), len(set(t.graph(loss))))
        for _ in range(2):
            dx, da, dy, duplicate = t.gradients(loss, [x, a, y, x])
            self.assertEqual(dx, 37)
            self.assertEqual(da, 9)
            np.testing.assert_array_equal(dy, [0, 0])
            self.assertEqual(duplicate, dx)
        self.assertEqual(t.gradients(T(42), [x])[0], 0)

    def test_reverse_pass_uses_an_iterative_walk(self):
        x = T(0, True)
        y = x
        for _ in range(3000):
            y = y + 1
        self.assertEqual(t.gradients(y, [x])[0], 1)

    def test_powers_at_zero_and_negative_bases(self):
        x, y = T(-2, True), T(3, True)
        self.assertEqual(t.gradients(x ** y, [x])[0], 12)
        with self.assertRaises(ValueError):
            t.gradients(x ** y, [y])
        z = T(0, True)
        self.assertEqual(t.gradients(z ** 0, [z])[0], 0)
        self.assertEqual(t.gradients(z ** 1, [z])[0], 1)
        self.assertEqual(t.gradients(z ** y, [y])[0], 0)

    def test_shape_and_resource_limits(self):
        x = T(np.ones((1001, 1)))
        y = T(np.ones((1, 1001)))
        wide = T(np.ones((500, 500)))
        for fn in (
            lambda: x + y, lambda: x @ y, lambda: wide @ wide,
            lambda: t.check_shape((2,) * (t.MAX_RANK + 1)),
            lambda: t.check_shape((-1, 4)), lambda: t.check_shape((0,)),
            lambda: t.check_shape((True,)), lambda: t.check_shape((2.5,)),
            lambda: t.stack([wide] * 5),
        ):
            with self.subTest(fn=fn), self.assertRaises(ValueError):
                fn()

    def test_invalid_operations_are_errors(self):
        x = T([1, 2], True)
        z = T(0, True)
        for fn in (
            lambda: x / z, lambda: x % z, lambda: z ** -1, lambda: (-x) ** 0.5,
            lambda: t.sqrt(-x), lambda: t.log(z), lambda: t.exp(T(1000)),
            lambda: T(1e308) * 2, lambda: x + T([1, 2, 3]),
            lambda: t.gradients(t.sqrt(z), [z]), lambda: t.gradients(x, [x]),
            lambda: x[2], lambda: x[-3], lambda: x[1, 2], lambda: x[1.2],
            lambda: t.transpose(x), lambda: t.reshape(x, (3,)), lambda: t.stack([]),
            lambda: t.stack([z, x]), lambda: t.mean(x, 2), lambda: t.sum(z, 0),
            lambda: x @ z, lambda: x @ T([1, 2, 3]), lambda: t.softmax(z),
            lambda: t.cross_entropy(x, x), lambda: t.cross_entropy(x, z),
            lambda: t.cross_entropy(x, T([-1, 2])),
        ):
            with self.subTest(fn=fn), self.assertRaises(ValueError):
                fn()


if __name__ == "__main__":
    unittest.main()
