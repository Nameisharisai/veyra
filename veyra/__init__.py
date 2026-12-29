"""Veyra language embedding API."""

__version__ = "0.2.0"

from .errors import VeyraError


def check(source):
    """Parse and check names, assignments, call arities and statement context."""
    from .frontend import parse
    from .analysis import validate
    tree = parse(source)
    validate(tree)
    return tree


def run(source, filename="<input>", *, seed=0, allow_read=False, output=print,
        budget=1_000_000, parameters=None):
    """Execute in a fresh environment. Return a snapshot of trained parameters."""
    from .runtime import Runtime
    tree = check(source)
    return Runtime(filename, seed, allow_read, output, budget, parameters).run(tree)


__all__ = ["run", "check", "VeyraError", "__version__"]
