"""Command-line entry point. Reading data and writing checkpoints are opt-in."""

import argparse
from pathlib import Path
import sys

from . import VeyraError, __version__, check, run
from .storage import load_parameters, read_text, save_parameters


def main(argv=None):
    parser = argparse.ArgumentParser(prog="veyra", description="Run a Veyra program.")
    parser.add_argument("file", nargs="?", type=Path, help="UTF-8 .vey source file")
    parser.add_argument("-e", "--eval", dest="code", help="execute inline source")
    parser.add_argument("--version", action="version", version=f"Veyra {__version__}")
    parser.add_argument("--check", action="store_true", help="validate without executing")
    parser.add_argument("--seed", type=int, default=0, help="random seed (default 0)")
    parser.add_argument("--budget", type=int, default=1_000_000,
                        help="evaluation limit (default 1000000)")
    parser.add_argument("--allow-read", action="store_true", help="allow local CSV and text reads")
    parser.add_argument("--save", type=Path, help="write parameters to a JSON checkpoint")
    parser.add_argument("--load", type=Path, help="initialize parameters from JSON")
    args = parser.parse_args(argv)
    if (args.file is None) == (args.code is None):
        parser.error("provide a source file or -e 'source'")
    if args.budget < 1 or args.seed < 0:
        parser.error("budget must be positive and seed must be nonnegative")
    if args.check and (args.save or args.load):
        parser.error("--check cannot load or save parameters")
    filename = str(args.file) if args.file else "<eval>"
    try:
        if args.save:
            if args.save.suffix.lower() != ".json":
                parser.error("--save requires a .json filename")
            if args.file and args.save.resolve() == args.file.resolve():
                parser.error("refusing to overwrite the source file")
        source = read_text(args.file, 4_000_003) if args.file else args.code
        source = source.replace("\r\n", "\n").replace("\r", "\n")
        if args.check:
            check(source)
            print(f"{filename}: OK")
            return 0
        params = load_parameters(args.load) if args.load else None
        result = run(source, filename, seed=args.seed, allow_read=args.allow_read,
                     budget=args.budget, parameters=params)
        if args.save:
            save_parameters(args.save, result)
        return 0
    except VeyraError as exc:
        print(exc.render(source, filename), file=sys.stderr)
    except ModuleNotFoundError as exc:
        if exc.name != "numpy":
            raise
        print("Veyra needs NumPy. Install with 'python3 -m pip install .' in the project folder.",
              file=sys.stderr)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"veyra: {exc}", file=sys.stderr)
    except KeyboardInterrupt:
        return 130
    return 1


if __name__ == "__main__":
    sys.exit(main())
