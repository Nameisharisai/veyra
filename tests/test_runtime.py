"""Language semantics, optimizer invariants, and regression tests."""

import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from veyra import check, run, VeyraError
from veyra.runtime import Runtime


def lines(source, **kwargs):
    result = []
    run(source, output=result.append, **kwargs)
    return result


class LanguageTests(unittest.TestCase):
    def test_precedence_and_control(self):
        self.assertEqual(lines("""
            print(-2 ** 2, 2 ** 3 ** 2, 2 ** -2)
            print(false and 1 / 0 > 0, true or 1 / 0 > 0)
            var s = 0
            for i in 1..6 {
                if i % 2 == 0 { s = s + i } else { s = s - i }
            }
            print(s, not s == 0)
        """), ["-4 512 0.25", "false true", "-3 true"])

    def test_functions_and_lexical_scope(self):
        self.assertEqual(lines("""
            let x = 9
            fn f(n) {
                if n == 0 { return x }
                return n * f(n - 1)
            }
            fn apply(g, x) { return g(x) }
            print(apply(f, 3))
            if true { let x = 0; print(f(0)) }
        """), ["54", "9"])

    def test_validation_precedes_side_effects(self):
        for bad in ["let x = unknown", "let x = 1; x = 2", "let x = 1; let x = 2",
                    "fn f() { return ghost }", "return 2", "sin(1, 2)",
                    "var x = 1; fn f() { x = 2 }", "fn f() { step 2 by 1 }",
                    "if false { param x = 1 }", "for i in 0..1 { i = 1 }",
                    "param w = 1; w = 2", "fn f(x) {return x}; f()"]:
            with self.subTest(bad=bad):
                printed = []
                with self.assertRaises(VeyraError):
                    run("print(123)\n" + bad, output=printed.append)
                self.assertEqual(printed, [])

    def test_no_execution_on_check(self):
        check('print(1/0); csv("missing.csv")')
        with self.assertRaisesRegex(VeyraError, "initialized"):
            run('fn f() { return x }; f(); let x = 1')

    def test_source_location_and_stack(self):
        code = "fn divide(x) {\n  return 1 / x\n}\ndivide(0)"
        with self.assertRaises(VeyraError) as caught:
            run(code)
        msg = caught.exception.render(code, "bad.vey")
        self.assertIn("bad.vey:2:12", msg)
        self.assertIn("called divide at bad.vey:4:", msg)
        self.assertIn("^", msg)

    def test_shape_contracts(self):
        run("let a: [] = 1; var x: [2] = [a, 2]; x = -x")
        for bad in ["let x: [] = [1]", "param w: [3, 2] = zeros(2, 3)",
                    "var x: [2] = [1, 2]; x = 2"]:
            with self.assertRaisesRegex(VeyraError, "expects shape"):
                run(bad)

    def test_indexing_and_shapes(self):
        self.assertEqual(lines("""
            let x = reshape(arange(6), 2, 3)
            print(shape(x), len(shape(2)), len(x), shape(x)[-1], x[1, -2])
            print(mean(column(x, 1)), sum(x, -1)[1], argmax(x)[0])
            print(concat(x, x)[3, 2])
        """), ["[2, 3] 0 2 3 4", "2.5 12 2", "5"])

    def test_bad_input_is_diagnosed(self):
        for bad in ["1(2)", "sqrt(-1)", "exp(800)", "1 / 0", "ones(-1)", "ones(1.5)",
                    "zeros(1000, 1001)", "zeros(1001, 1) + zeros(1, 1001)",
                    "1 + true", "len(1)", "[]", "[1, [2]]", "[1][1]", "[1][0.1]",
                    "shape(1)[0]", "false or 1", "mse([1], 1)", "assert(false)",
                    'csv("a.csv")', 'grad(1, 1)', 'arange(0)', 'true == 1', 'if 1 {}']:
            with self.subTest(bad=bad), self.assertRaises(VeyraError):
                run(bad, output=lambda _: None)

    def test_resource_limits(self):
        with self.assertRaisesRegex(VeyraError, "budget"):
            run("for i in 0..10000000000 {}", budget=20)
        with self.assertRaisesRegex(VeyraError, "nesting"):
            run("fn f(x) { return f(x) }; f(1)")

    def test_seeds_are_local(self):
        self.assertEqual(lines("print(randn(4))"), lines("print(randn(4))", seed=0))
        self.assertNotEqual(lines("print(randn(4))"), lines("print(randn(4))", seed=1))


class TrainingTests(unittest.TestCase):
    def test_gradients_and_detach(self):
        run("""
            fn f(x) { return sum(x * x + detach(x)) }
            assert(mse(grad(f, [1, -2]), [2, -4]) == 0)
            fn constant(x) { return 42 }
            assert(grad(constant, 1) == 0)
            assert(abs(grad(sin, 0) - 1) < 1e-10)
        """)

    def test_grad_rejects_side_effects_and_nesting(self):
        for expr in ["grad(sin, x)", "print(x)", "randn()", 'csv("data.csv")']:
            with self.assertRaisesRegex(VeyraError, "inside grad"):
                run(f"fn f(x) {{ return {expr} }}; grad(f, 1)")

    def test_step_is_simultaneous(self):
        self.assertEqual(run("param x = 2; param y = 3; param z = 8; step x*y by 0.5"),
                         {"x": 0.5, "y": 2.0, "z": 8.0})

    def test_adam_matches_reference_updates(self):
        p = run("param x = 2; for i in 0..20 { step x**2 by 0.05 using adam }")
        x, m, v = 2, 0, 0
        for i in range(1, 21):
            m = 0.9 * m + 0.1 * (2 * x)
            v = 0.999 * v + 0.001 * (2 * x) ** 2
            x -= 0.05 * (m / (1 - 0.9**i)) / (math.sqrt(v / (1 - 0.999**i)) + 1e-8)
        self.assertAlmostEqual(p["x"], x, places=12)

    def test_stale_and_invalid_updates(self):
        for bad in ["let old = x*x; step old by 1; step old by 1",
                    "let old = x; step x by 1; step old+x by 1",
                    "step 1 by 0.1", "step [x] by 1", "step x by 0"]:
            with self.subTest(bad=bad), self.assertRaises(VeyraError):
                run("param x = 2; " + bad)

    def test_failed_update_is_atomic(self):
        r = Runtime("<input>", 0, False, print, 1000, None)
        with self.assertRaises(VeyraError):
            r.run(check("param x = 0; param y = 1; step x*1e300+y by 0.1 using adam"))
        for name, expected in (("x", 0), ("y", 1)):
            self.assertEqual(r.params[name].value.data.item(), expected)
            self.assertIsNone(r.params[name].adam)

    def test_checkpoint_rejection(self):
        for params in [{}, {"y": 2}, {"x": [1]}, {"x": True}, {"x": "1"},
                       {"x": float("nan")}, {"x": None}]:
            with self.subTest(params=params), self.assertRaises(VeyraError):
                run("param x = 1", parameters=params)

    def test_csv_path_and_format(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "sub"
            folder.mkdir()
            outside = root / "private.csv"
            outside.write_text("1,2")
            (folder / "link.csv").symlink_to(outside)
            opts = dict(filename=folder / "test.vey", allow_read=True)
            for name in ["../private.csv", str(outside), "link.csv", "missing.csv"]:
                with self.assertRaises(VeyraError):
                    run(f'csv("{name}")', **opts)
            for data in ["1,2\n3", "x,y", "", "nan", "inf"]:
                (folder / "bad.csv").write_text(data)
                with self.assertRaises(VeyraError):
                    run('csv("bad.csv")', **opts)
