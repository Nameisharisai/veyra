"""Tree-walking evaluator and transactional optimizer for Veyra."""

import operator
from dataclasses import dataclass
from pathlib import Path
import weakref

import numpy as np

from . import tensor as T
from .analysis import ARITIES, check_arity, fail
from .errors import VeyraError
from .frontend import Node
from .storage import read_csv, local_data
from . import sequence
from .tensor import Tensor

ARITHMETIC = {
    "+": operator.add, "-": operator.sub, "*": operator.mul,
    "/": operator.truediv, "@": operator.matmul, "%": operator.mod,
    "**": operator.pow,
}
COMPARE = {
    "==": operator.eq, "!=": operator.ne, "<": operator.lt,
    ">": operator.gt, "<=": operator.le, ">=": operator.ge,
}
UNARY = {name: getattr(T, name) for name in
         "exp log sqrt abs tanh sigmoid relu sin cos transpose softmax layer_norm".split()}


@dataclass
class Binding:
    value: object
    shape: object = None
    adam: object = None


@dataclass(frozen=True)
class Builtin:
    name: str


class Returned(Exception):
    pass


def tensor(value):
    if not isinstance(value, Tensor):
        raise ValueError("expected a number or tensor")
    return value


def scalar(value):
    if tensor(value).shape:
        raise ValueError(f"expected a scalar, got shape {list(value.shape)}")
    return float(value.data)


def integer(value):
    x = scalar(value)
    if not x.is_integer() or abs(x) > 2**53 - 1:
        raise ValueError("expected an exact integer in the safe float64 range")
    return int(x)


def boolean(value):
    if not isinstance(value, bool):
        raise ValueError("expected a boolean, use a comparison")
    return value


def verify_shape(name, value, shape):
    if shape is not None and tensor(value).shape != shape:
        raise ValueError(f"'{name}' expects shape {list(shape)}, got {list(value.shape)}")


def display(value):
    if isinstance(value, Tensor):
        if not value.shape:
            return format(scalar(value), ".12g")
        return np.array2string(value.data, separator=", ", precision=8, threshold=128)
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, tuple):
        return str(list(value))
    if isinstance(value, (Node, Builtin)):
        name = value.value[0] if isinstance(value, Node) else value.name
        return f"<function {name}>"
    return "()" if value is None else str(value)


def binary(op, a, b):
    if op in COMPARE:
        if isinstance(a, Tensor):
            a, b = scalar(a), scalar(b)
        elif type(a) is not type(b) or not isinstance(a, (bool, str)):
            raise ValueError("compare two scalars, two strings or two booleans")
        return bool(COMPARE[op](a, b))
    if op == "+" and isinstance(a, str) and isinstance(b, str):
        if len(a) + len(b) > 1_000_000:
            raise ValueError("string length limit exceeded")
        return a + b
    return ARITHMETIC[op](tensor(a), tensor(b))


def optimize(loss, rate, method, params):
    """Prepare every candidate before changing any weight or moment."""
    scalar(loss)
    lr = scalar(rate)
    if lr <= 0:
        raise ValueError("learning rate must be positive")
    current = {id(b.value): b for b in params.values()}
    leaves = T.leaves(loss)
    if not leaves:
        raise ValueError("loss must depend on at least one parameter")
    if any(id(t) not in current for t in leaves):
        raise ValueError("stale loss, recompute it with the current parameters")
    updates = []
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for t, g in zip(leaves, T.gradients(loss, leaves)):
            b = current[id(t)]
            state = None
            direction = g
            if method == "adam":
                n, m, v = b.adam or (0, 0.0, 0.0)
                n += 1
                m = 0.9 * m + 0.1 * g
                v = 0.999 * v + 0.001 * g * g
                state = (n, m, v)
                direction = (m / (1 - 0.9**n)) / (np.sqrt(v / (1 - 0.999**n)) + 1e-8)
            new = Tensor(t.data - lr * direction, requires_grad=True)
            updates.append((b, new, state))
    for b, new, state in updates:
        b.value, b.adam = new, state


class Runtime:
    def __init__(self, filename, seed, allow_read, output, budget, parameters):
        self.base = Path(filename).resolve().parent
        self.allow_read = allow_read
        self.output = output
        self.rng = np.random.default_rng(seed)
        self.fuel = budget
        self.params = {}
        self.param_elements = 0
        self.live = {}
        self.live_bytes = 0
        self.initial = parameters
        self.globals = {name: Binding(Builtin(name)) for name in ARITIES}
        self.scopes = [self.globals]
        self.depth = 0
        self.differentiating = False

    def run(self, tree):
        names = {s.value for s in tree if s.kind == "param"}
        if self.initial is not None and set(self.initial) != names:
            raise VeyraError("checkpoint parameter names must match the program")
        for node in tree:
            if node.kind == "fn":
                self.globals[node.value[0]] = Binding(node)
        self.execute(tree)
        return {k: b.value.data.tolist() for k, b in self.params.items()}

    def tick(self, node):
        self.fuel -= 1
        if self.fuel < 0:
            fail(node, "execution budget exhausted")

    def lookup(self, name):
        for scope in reversed(self.scopes):
            if name in scope:
                return scope[name]
        raise ValueError(f"'{name}' has not been initialized yet")

    def execute(self, body, local=None):
        if local is not None:
            self.scopes.append(local)
        try:
            for stmt in body:
                self.evaluate(stmt)
        finally:
            if local is not None:
                self.scopes.pop()

    def track(self, value):
        # Count distinct arrays still reachable across statements. Views can
        # keep an entire backing allocation alive. Count the backing store once.
        if not isinstance(value, Tensor):
            return
        array = value.data
        while isinstance(array.base, np.ndarray):
            array = array.base
        key = id(array)
        if key in self.live or array.nbytes < 512:
            return
        size = array.nbytes
        if self.live_bytes + size > 128 * 1024 * 1024:
            raise ValueError("live tensor storage limit exceeded, reduce batch or graph size")
        self.live_bytes += size
        owner = weakref.ref(self)

        def released(ref):
            runtime = owner()
            if runtime is not None:
                runtime.live_bytes -= size
                runtime.live.pop(key, None)

        self.live[key] = weakref.ref(array, released)

    def evaluate(self, node):
        self.tick(node)
        try:
            result = self.visit(node)
            self.track(result)
            return result
        except RecursionError:
            fail(node, "call nesting limit exceeded")
        except (ValueError, ArithmeticError, IndexError, OSError) as exc:
            fail(node, str(exc))

    def visit(self, node):
        k, v, c = node.kind, node.value, node.children
        ev = self.evaluate
        if k == "fn":
            return
        if k in ("let", "var", "param", "set"):
            value = ev(c[0])
            if k == "set":
                target = self.lookup(v)
                verify_shape(v, value, target.shape)
                target.value = value
                return
            verify_shape(v, value, node.shape)
            if k == "param":
                data = tensor(value).data
                self.param_elements += data.size
                if self.param_elements > 2_000_000:
                    fail(node, "combined parameter limit exceeded")
                if self.initial is not None:
                    try:
                        saved = np.asarray(self.initial[v])
                    except (TypeError, ValueError, OverflowError):
                        raise ValueError(f"invalid checkpoint value for '{v}'") from None
                    if saved.dtype.kind not in "iuf" or saved.shape != data.shape:
                        raise ValueError(f"checkpoint '{v}' must be numeric with shape {list(data.shape)}")
                    data = saved
                value = Tensor(data, requires_grad=True)
            binding = Binding(value, node.shape)
            self.scopes[-1][v] = binding
            if k == "param":
                self.params[v] = binding
            return
        if k == "expr":
            ev(c[0])
            return
        if k == "return":
            raise Returned(ev(c[0]))
        if k == "if":
            branch = 1 if boolean(ev(c[0])) else 2
            if branch < len(c):
                self.execute(c[branch].children, {})
            return
        if k == "for":
            start, end = integer(ev(c[0])), integer(ev(c[1]))
            for i in range(start, end):
                self.tick(node)
                self.execute(c[2].children, {v: Binding(Tensor(i))})
            return
        if k == "step":
            optimize(ev(c[0]), ev(c[1]), v, self.params)
            return
        if k == "number":
            return Tensor(v)
        if k in ("bool", "string"):
            return v
        if k == "name":
            return self.lookup(v).value
        if k == "array":
            return T.stack(tensor(ev(item)) for item in c)
        if k == "index":
            base = ev(c[0])
            idx = tuple(integer(ev(i)) for i in c[1:])
            if isinstance(base, tuple) and len(idx) == 1:
                return Tensor(base[idx[0]])
            return tensor(base)[idx]
        if k == "unary":
            value = ev(c[0])
            if v == "not":
                return not boolean(value)
            return -tensor(value) if v == "-" else tensor(value)
        if k == "binary":
            left = ev(c[0])
            if v == "and":
                return boolean(left) and boolean(ev(c[1]))
            if v == "or":
                return boolean(left) or boolean(ev(c[1]))
            return binary(v, left, ev(c[1]))
        if k == "call":
            return self.call(node, ev(c[0]), [ev(arg) for arg in c[1:]])
        raise RuntimeError(f"unknown node {k}")

    def call(self, node, fn, args):
        if isinstance(fn, Builtin):
            check_arity(node, fn.name, len(args), ARITIES[fn.name])
            return self.builtin(node, fn.name, args)
        if not isinstance(fn, Node) or fn.kind != "fn":
            fail(node, "expected a function")
        name, names = fn.value
        check_arity(node, name, len(args), (len(names), len(names)))
        if self.depth >= 64:
            fail(node, "call nesting limit exceeded")
        previous = self.scopes
        self.scopes = [self.globals, {n: Binding(a) for n, a in zip(names, args)}]
        self.depth += 1
        try:
            self.execute(fn.children)
        except Returned as result:
            return result.args[0]
        except VeyraError as err:
            err.frames.append((name, node.line, node.col))
            raise
        finally:
            self.scopes = previous
            self.depth -= 1

    def builtin(self, node, name, args):
        if self.differentiating and name in ("grad", "randn", "csv", "print", "read_text", "randint", "sample"):
            fail(node, f"{name} is unavailable inside grad")
        if name == "print":
            parts = []
            length = 0
            for arg in args:
                text = display(arg)
                length += len(text) + 1
                if length > 1_000_001:
                    fail(node, "print exceeds string length limit")
                parts.append(text)
            self.output(" ".join(parts))
            return
        if name == "assert":
            if not boolean(args[0]):
                fail(node, display(args[1]) if len(args) > 1 else "assertion failed")
            return
        if name == "read_text":
            if not self.allow_read:
                fail(node, "read_text requires --allow-read")
            text = local_data(self.base, args[0], ".txt", 4_000_003)
            text = text.replace("\r\n", "\n").replace("\r", "\n")
            if len(text) > T.MAX_ELEMENTS:
                fail(node, "text exceeds character limit")
            return text
        if name == "encode":
            return sequence.encode(*args)
        if name == "decode":
            return sequence.decode(tensor(args[0]), args[1])
        if name == "randint":
            low, high, count = map(integer, args)
            T.check_shape((count,))
            if low >= high:
                fail(node, "randint requires low < high")
            return Tensor(self.rng.integers(low, high, size=count))
        if name == "csv":
            if not self.allow_read:
                fail(node, "csv requires --allow-read")
            return Tensor(read_csv(self.base, args[0], T.MAX_ELEMENTS))
        if name == "grad":
            x = Tensor(tensor(args[1]).data, requires_grad=True)
            self.differentiating = True
            try:
                y = tensor(self.call(node, args[0], [x]))
                scalar(y)
                return Tensor(T.gradients(y, [x])[0])
            finally:
                self.differentiating = False
        if name in ("zeros", "ones", "randn"):
            dims = tuple(map(integer, args))
            T.check_shape(dims)
            create = {"zeros": np.zeros, "ones": np.ones, "randn": self.rng.standard_normal}
            return Tensor(create[name](dims))
        if name == "len" and isinstance(args[0], (tuple, str)):
            return Tensor(len(args[0]))
        x = tensor(args[0])
        if name == "sample":
            return sequence.sample(x, scalar(args[1]), self.rng)
        if name == "slice":
            return sequence.section(x, integer(args[1]), integer(args[2]))
        if name == "windows":
            return sequence.windows(x, tensor(args[1]), integer(args[2]))
        if name == "embedding":
            return T.embedding(x, tensor(args[1]))
        if name == "one_hot":
            return T.one_hot(x, integer(args[1]))
        if name == "token_loss":
            return T.token_loss(x, tensor(args[1]))
        if name == "causal_attention":
            return T.causal_attention(x, tensor(args[1]), tensor(args[2]), integer(args[3]))
        if name == "arange":
            stop = integer(x)
            T.check_shape((stop,))
            return Tensor(np.arange(stop, dtype=np.float64))
        if name in UNARY:
            return UNARY[name](x)
        if name == "detach":
            return Tensor(x.data)
        if name == "shape":
            return x.shape
        if name == "len":
            if not x.shape:
                fail(node, "len expects a non-scalar tensor or shape")
            return Tensor(x.shape[0])
        if name == "reshape":
            return T.reshape(x, tuple(map(integer, args[1:])))
        if name in ("sum", "mean"):
            axis = integer(args[1]) if len(args) == 2 else None
            return (T.sum if name == "sum" else T.mean)(x, axis)
        if name == "argmax":
            if not x.shape:
                fail(node, "argmax expects a non-scalar tensor")
            return Tensor(np.argmax(x.data, axis=-1))
        if name == "column":
            if len(x.shape) != 2:
                fail(node, "column expects a matrix")
            return x[:, integer(args[1])]
        y = tensor(args[1])
        if name == "concat":
            return T.concat(x, y)
        if name == "cross_entropy":
            return T.cross_entropy(x, y)
        if name == "mse":
            if x.shape != y.shape:
                fail(node, "mse expects equal shapes to avoid accidental broadcasting")
            diff = x - y
            return T.mean(diff * diff)
        raise RuntimeError(f"unknown builtin {name}")
