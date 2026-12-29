import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from veyra import VeyraError, run


class SequenceTests(unittest.TestCase):
    def test_token_round_trip(self):
        run("""
            let alphabet = "αβ🌍"
            let ids = encode("βα🌍", alphabet)
            assert(len(alphabet) == 3)
            assert(mse(ids, [1, 0, 2]) == 0)
            assert(decode(ids, alphabet) == "βα🌍")
            assert(decode(0, alphabet) == "α")
        """)

    def test_overlap_and_slice_gradients(self):
        run("""
            fn total(x) { return sum(windows(x, [0, 1, 1], 2)) }
            fn crop(x) { return sum(slice(x, 1, 3)) }
            assert(mse(grad(total, arange(4)), [1, 3, 2, 0]) == 0)
            assert(mse(grad(crop, arange(4)), [0, 1, 1, 0]) == 0)
        """)

    def test_sample_and_randint(self):
        source = """
            assert(sample([-1, 2, 1], 0) == 1)
            assert(sample([1e308, -1e308], 0.01) == 0)
            print(randint(-10, 10, 12), sample([1, 2, 3], 2))
        """
        first, second = [], []
        run(source, seed=22, output=first.append)
        run(source, seed=22, output=second.append)
        self.assertEqual(first, second)

    def test_invalid_inputs(self):
        for code in ['encode("a", "aa")', 'encode("b", "a")', 'decode([1.5], "abc")',
                     'decode(-1, "a")', 'decode([[0]], "a")', 'sample([1], -1)',
                     'sample(4, 0)', 'randint(2, 2, 5)', 'randint(0, 2, 0)',
                     'slice([1], 0, 2)', 'windows(arange(2), [1], 2)',
                     'windows([1], [-1], 1)', 'windows(ones(1001), zeros(1001), 1001)',
                     'fn f(x) {return sample(x, 1)}; grad(f, [1, 2])']:
            with self.subTest(code=code), self.assertRaises(VeyraError):
                run(code)

    def test_text_is_opt_in_and_confined(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            folder = base / "data"
            folder.mkdir()
            (base / "outside.txt").write_text("outside")
            (folder / "data.txt").write_bytes(b"abc\r\n")
            (folder / "code.vey").write_text("print(42)")
            path = folder / "script.vey"
            with self.assertRaisesRegex(VeyraError, "--allow-read"):
                run('read_text("data.txt")', path)
            run('assert(read_text("data.txt") == "abc\\n")', path, allow_read=True)
            for name in ["../outside.txt", "code.vey", str(base / "outside.txt")]:
                with self.assertRaises(VeyraError):
                    run(f'read_text("{name}")', path, allow_read=True)
