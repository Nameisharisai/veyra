"""Syntax and diagnostics independent of the numerical backend."""

import random
import unittest

from veyra.errors import VeyraError
from veyra.frontend import MAX_DEPTH, MAX_RANK, MAX_SOURCE_CHARS, MAX_TOKENS, parse


def tree(node):
    if node.kind in ("binary", "unary", "call", "index", "array"):
        return (node.value or node.kind, *(tree(x) for x in node.children))
    return node.value


def expr(source):
    statement, = parse(source)
    return tree(statement.children[0])


class FrontendTests(unittest.TestCase):
    def test_precedence_and_associativity(self):
        self.assertEqual(expr("-2**3**-4"), ("-", ("**", 2, ("**", 3, ("-", 4)))))
        self.assertEqual(expr("x - y - z"), ("-", ("-", "x", "y"), "z"))
        self.assertEqual(expr("a+b@c*d/e%f"),
                         ("+", "a", ("%", ("/", ("*", ("@", "b", "c"), "d"), "e"), "f")))
        self.assertEqual(expr("not a == b or x < 2 and true"),
                         ("or", ("not", ("==", "a", "b")), ("and", ("<", "x", 2), True)))
        self.assertEqual(expr("f(x)[i,j](y)"),
                         ("call", ("index", ("call", "f", "x"), "i", "j"), "y"))
        self.assertEqual(expr("((x + 1) * +2)"), ("*", ("+", "x", 1), ("+", 2)))

    def test_literals_and_continuations(self):
        self.assertEqual(expr("[.25, 2., 3e-1, 4.5E+3,]"), ("array", .25, 2, .3, 4500))
        self.assertEqual(expr(r'''["one\t#\n", 'λ\'\\', false]'''),
                         ("array", "one\t#\n", "λ'\\", False))
        self.assertEqual(expr("f(\n [\n1,\n2,\n], # ok\n x +\ny,\n)"),
                         ("call", "f", ("array", 1, 2), ("+", "x", "y")))
        self.assertEqual(expr("x ** # power\r\n 2 +\r 1"), ("+", ("**", "x", 2), 1))
        self.assertEqual(parse("# only comments ;\r\n;;  \n# end"), [])

    def test_statements(self):
        source = """
            fn model(x, y,) {
                if x != y { return x }
                # otherwise
                else { return y }
            }
            var result = 0
            for i in 0..10
            {
                result = model(i, result); print(result)
            }
            if true {}
            print(result)"""
        fn, declaration, loop, condition, last = parse(source)
        self.assertEqual((fn.kind, fn.value), ("fn", ("model", ("x", "y"))))
        branch, = fn.children
        self.assertEqual([n.kind for n in branch.children], ["binary", "block", "block"])
        self.assertEqual(branch.children[1].children[0].kind, "return")
        self.assertEqual((declaration.kind, declaration.value), ("var", "result"))
        self.assertEqual((loop.kind, loop.value), ("for", "i"))
        self.assertEqual([n.value for n in loop.children[:2]], [0, 10])
        self.assertEqual([n.kind for n in loop.children[2].children], ["set", "expr"])
        self.assertEqual(len(condition.children), 2)
        self.assertEqual(last.kind, "expr")

    def test_shapes_and_optimizers(self):
        nodes = parse("""
            param W: [2, 3] = randn(2, 3)
            let b: [] = 0
            var a: [2,] = [1,2]
            let rate =
                .01
            step loss by rate
            step loss by rate using adam
            step loss by rate using sgd
        """)
        self.assertEqual([x.shape for x in nodes[:4]], [(2, 3), (), (2,), None])
        self.assertEqual([x.value for x in nodes[4:]], [None, "adam", "sgd"])
        for node in nodes[4:]:
            self.assertEqual(node.kind, "step")
            self.assertEqual([x.value for x in node.children], ["loss", "rate"])

    def test_locations(self):
        binding, = parse("\r\n  let v = 1 +\r\n   2")
        self.assertEqual((binding.line, binding.col), (2, 3))
        add, = binding.children
        self.assertEqual((add.line, add.col), (2, 13))
        self.assertEqual((add.children[1].line, add.children[1].col), (3, 4))
        for source, location in [("# hi\n  !", (2, 3)), ("let y = # ok\n  )", (2, 3)),
                                 ('x = "abc', (1, 5)), (r'"bad\q"', (1, 5)),
                                 ("let x = 1\r\nlet x = ", (2, 9))]:
            with self.subTest(source=source), self.assertRaises(VeyraError) as error:
                parse(source)
            self.assertEqual((error.exception.line, error.exception.col), location)

    def test_invalid_programs(self):
        for source in [
            "0.2.3", "2e+", "1e99999", "0x1", "1_2", "123abc", "'bad\n'",
            "if true {", "} 4", "(a, b)", "let x = 2 let y = 3", "return",
            "let true = 3", "if true print(1)", "a < b < c", "x[ ]", "[,]",
            "fn f(a,a) {}", "fn f(a b) {}", "for x in 1,2 {}", "x[0] = 1",
            "step f by 1 using rms", "step loss = 1", "step x by y using",
            "let x: [-1] = 0", "let x: [0] = 0", "let x: [2.0] = 0",
            "let x: [2e0] = 0", "let x: [n] = 0", "let x: [1 2] = 0",
            "let x: [" + "1," * (MAX_RANK + 1) + "] = 0",
        ]:
            with self.subTest(source=source), self.assertRaises(VeyraError):
                parse(source)

    def test_resource_limits(self):
        count = MAX_DEPTH + 1
        for source in [
            "("*count + "1" + ")"*count,
            "if true {"*count + "}"*count,
            "1+"*count + "1", "1**"*count + "1", "-"*count + "1",
            "f" + "()"*count, " "* (MAX_SOURCE_CHARS + 1), ";"*(MAX_TOKENS + 1),
        ]:
            with self.assertRaises(VeyraError):
                parse(source)

    def test_random_input_yields_only_language_errors_or_a_tree(self):
        rng = random.Random(171)
        for _ in range(1000):
            source = "".join(rng.choices("a1. #\n\\\"'()[]{},;+%=@", k=rng.randrange(64)))
            try:
                parse(source)
            except VeyraError as error:
                self.assertGreaterEqual(error.line, 1)
                self.assertGreaterEqual(error.col, 1)


if __name__ == "__main__":
    unittest.main()
