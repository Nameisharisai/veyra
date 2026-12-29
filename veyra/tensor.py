"""Finite float64 tensors and a small, functional reverse-mode differentiation engine.

Every tracked result keeps an edge to each tracked operand. Each edge stores a
pullback, which maps an output gradient to that operand's gradient. Gradients
live in a per-call dictionary, so a graph can safely be differentiated twice.
"""

import math
from functools import wraps

import numpy as np

MAX_ELEMENTS = 1_000_000
MAX_RANK = 16
MAX_MATMUL_OPS = 100_000_000


def _integer(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def check_shape(shape):
    """Validate dimensions *before* allocating or materializing a broadcast."""
    shape = tuple(shape)
    if len(shape) > MAX_RANK:
        raise ValueError(f"tensor rank exceeds the limit of {MAX_RANK}")
    if any(not _integer(d) or d <= 0 for d in shape):
        raise ValueError(f"expected positive integer dimensions, got {shape}")
    shape = tuple(int(d) for d in shape)
    if math.prod(shape) > MAX_ELEMENTS:
        raise ValueError(f"shape {shape} exceeds the limit of {MAX_ELEMENTS} elements")
    return shape


def _finite(data, kind="tensor"):
    if not np.isfinite(data).all():
        raise ValueError(f"{kind} contains a non-finite value (NaN or infinity)")


def _guard(function):
    """Translate floating-point exceptions while allowing benign underflow."""
    @wraps(function)
    def checked(*args, **kwargs):
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise", under="ignore"):
                return function(*args, **kwargs)
        except (FloatingPointError, OverflowError) as error:
            raise ValueError(f"numeric error in {function.__name__}: {error}") from None
    return checked


def _broadcast(left, right):
    try:
        shape = np.broadcast_shapes(left, right)
    except ValueError:
        raise ValueError(f"cannot broadcast shapes {left} and {right}") from None
    return check_shape(shape)


def _unbroadcast(g, shape):
    """Undo replication on both prepended axes and length-one axes."""
    if g.shape == shape:
        return g
    padded = (1,) * (g.ndim - len(shape)) + shape
    axes = tuple(i for i, (a, b) in enumerate(zip(padded, g.shape)) if a != b)
    return g.sum(axis=axes, keepdims=True).reshape(shape)


def _matmul(a, b):
    # Some BLAS implementations (including Apple Accelerate) set spurious
    # floating-point flags for finite products. Inspect the result directly
    # in _result / gradients, while keeping strict errors for other operations.
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        return a @ b


def _matmul_grad(a, b, batch, shape):
    """Compute a batched product, summing over replicated input dimensions."""
    if math.prod(batch) * a.shape[-2] * b.shape[-1] <= MAX_ELEMENTS:
        return _unbroadcast(_matmul(a, b), shape)
    # A broadcasted gradient could exceed the size limit even when both
    # inputs and output fit. Contract those batch axes directly in this case.
    # For example, for (m,k) @ (b,k,n), dA = einsum('bmn,bkn->mk', dY, B).
    rank = len(batch)
    i, j, k = rank, rank + 1, rank + 2
    a_axes = list(range(rank + 2 - a.ndim, rank)) + [i, j]
    b_axes = list(range(rank + 2 - b.ndim, rank)) + [j, k]
    out_axes = [idx for idx, size in enumerate(shape[:-2], rank + 2 - len(shape)) if size > 1]
    return np.einsum(a, a_axes, b, b_axes, out_axes + [i, k]).reshape(shape)


class Tensor:
    """A numeric value with optional edges into the differentiation graph."""

    __slots__ = ("_data", "_requires_grad", "_edges")

    @_guard
    def __init__(self, data, requires_grad=False):
        raw = np.asarray(data)
        check_shape(raw.shape)
        if raw.dtype.kind not in "iuf":
            raise ValueError("expected real numeric tensor data")
        self._data = raw.astype(np.float64, copy=True)
        _finite(self._data)
        self._data.setflags(write=False)
        self._requires_grad = bool(requires_grad)
        self._edges = ()

    @property
    def shape(self):
        return self._data.shape

    @property
    def data(self):
        return self._data

    @property
    def requires_grad(self):
        return self._requires_grad

    def _operands(self, other):
        if not isinstance(other, Tensor):
            other = Tensor(other)
        _broadcast(self.shape, other.shape)
        return self.data, other.data, other

    @_guard
    def __add__(self, other):
        x, y, other = self._operands(other)
        return _result(x + y, (self, lambda g: g), (other, lambda g: g))

    @_guard
    def __sub__(self, other):
        x, y, other = self._operands(other)
        return _result(x - y, (self, lambda g: g), (other, lambda g: -g))

    @_guard
    def __mul__(self, other):
        x, y, other = self._operands(other)
        return _result(x * y, (self, lambda g: g * y), (other, lambda g: g * x))

    @_guard
    def __truediv__(self, other):
        x, y, other = self._operands(other)
        if np.any(y == 0):
            raise ValueError("division by zero")
        out = x / y
        return _result(out, (self, lambda g: g / y), (other, lambda g: -g * out / y))

    @_guard
    def __mod__(self, other):
        x, y, other = self._operands(other)
        if np.any(y == 0):
            raise ValueError("modulo by zero")
        return _result(x % y, (self, lambda g: g), (other, lambda g: -g * (x // y)))

    @_guard
    def __pow__(self, other):
        x, y, other = self._operands(other)
        if np.any((x < 0) & (y != np.trunc(y))):
            raise ValueError("fractional powers of negative numbers are not real")
        if np.any((x == 0) & (y < 0)):
            raise ValueError("zero cannot be raised to a negative power")
        out = np.power(x, y)

        def base_grad(g):
            # x**0 is constant, including at zero.
            return g * y * np.power(x, np.where(y == 0, 0, y - 1))

        def exponent_grad(g):
            if np.any(x < 0) or np.any((x == 0) & (y == 0)):
                raise ValueError("undefined exponent gradient for this base")
            return g * out * np.log(np.where(x == 0, 1, x))

        return _result(out, (self, base_grad), (other, exponent_grad))

    def __pos__(self):
        return self

    def __neg__(self):
        return _result(-self.data, (self, lambda g: -g))

    @_guard
    def __matmul__(self, other):
        if not isinstance(other, Tensor):
            other = Tensor(other)
        if not self.shape or not other.shape:
            raise ValueError("matrix multiplication requires at least one axis per operand")
        # Promote vectors to matrices temporarily, mirroring NumPy's @ operator.
        a = self.data[None, :] if self.data.ndim == 1 else self.data
        b = other.data[:, None] if other.data.ndim == 1 else other.data
        m, k = a.shape[-2:]
        if k != b.shape[-2]:
            raise ValueError(f"incompatible shapes for @: {self.shape} and {other.shape}")
        n = b.shape[-1]
        batch = _broadcast(a.shape[:-2], b.shape[:-2])
        expanded = check_shape(batch + (m, n))
        if math.prod(expanded) * k > MAX_MATMUL_OPS:
            raise ValueError(f"matrix multiplication exceeds {MAX_MATMUL_OPS} multiply-adds")

        def left_grad(g):
            grad = _matmul_grad(g.reshape(expanded), b.swapaxes(-1, -2), batch, a.shape)
            return grad.reshape(self.shape)

        def right_grad(g):
            grad = _matmul_grad(a.swapaxes(-1, -2), g.reshape(expanded), batch, b.shape)
            return grad.reshape(other.shape)

        return _result(_matmul(self.data, other.data), (self, left_grad), (other, right_grad))

    def __getitem__(self, index):
        index = index if isinstance(index, tuple) else (index,)
        if not index or len(index) > len(self.shape):
            raise ValueError(f"cannot use {len(index)} indices for shape {self.shape}")
        for axis, (i, size) in enumerate(zip(index, self.shape)):
            if isinstance(i, slice) and i == slice(None):
                continue
            if not _integer(i):
                raise ValueError("tensor indices must be integers or ':'")
            if not -size <= i < size:
                raise ValueError(f"index {i} is out of bounds for axis {axis} of size {size}")

        def scatter(g):
            grad = np.zeros(self.shape)
            grad[index] = g
            return grad

        return _result(self.data[index], (self, scatter))


def _result(value, *edges):
    """Keep only tracked edges. Internal operations can safely share read-only views."""
    result = object.__new__(Tensor)
    result._data = np.asarray(value, dtype=np.float64)
    check_shape(result.shape)
    _finite(result.data)
    result.data.setflags(write=False)
    result._edges = tuple((x, pullback) for x, pullback in edges if x.requires_grad)
    result._requires_grad = bool(result._edges)
    return result


def stack(items):
    """Build a literal from an iterable, failing before evaluating excess rows."""
    rows, edges = [], []
    for i, x in enumerate(items):
        if i == 0:
            shape = x.shape
            check_shape((1,) + shape)
            max_rows = MAX_ELEMENTS // x.data.size
        elif x.shape != shape:
            raise ValueError(f"ragged tensor literal: expected shape {shape}, got {x.shape}")
        if i >= max_rows:
            raise ValueError(f"tensor literal exceeds the limit of {MAX_ELEMENTS} elements")
        rows.append(x.data)
        if x.requires_grad:
            edges.append((x, lambda g, i=i: g[i]))
    if not rows:
        raise ValueError("empty tensors are not supported")
    return _result(np.array(rows, dtype=np.float64), *edges)


def concat(left, right):
    """Join two tensors along the first axis, preserving the other dimensions."""
    if not left.shape or not right.shape or left.shape[1:] != right.shape[1:]:
        raise ValueError("concat expects non-scalar tensors with matching trailing dimensions, "
                         f"got {left.shape} and {right.shape}")
    split = left.shape[0]
    check_shape((split + right.shape[0],) + left.shape[1:])
    return _result(np.concatenate((left.data, right.data), axis=0),
                   (left, lambda g: g[:split]), (right, lambda g: g[split:]))


def reshape(x, shape):
    shape = check_shape(shape)
    if math.prod(shape) != x.data.size:
        raise ValueError(f"cannot reshape {x.shape} to {shape}")
    return _result(x.data.reshape(shape), (x, lambda g: g.reshape(x.shape)))


def transpose(x):
    if x.data.ndim < 2:
        raise ValueError("transpose expects at least two axes")
    return _result(x.data.swapaxes(-1, -2), (x, lambda g: g.swapaxes(-1, -2)))


@_guard
def exp(x):
    out = np.exp(x.data)
    return _result(out, (x, lambda g: g * out))


@_guard
def log(x):
    if np.any(x.data <= 0):
        raise ValueError("log requires positive values")
    return _result(np.log(x.data), (x, lambda g: g / x.data))


@_guard
def sqrt(x):
    if np.any(x.data < 0):
        raise ValueError("sqrt requires non-negative values")
    out = np.sqrt(x.data)
    return _result(out, (x, lambda g: g / (2 * out)))


def abs(x):
    return _result(np.abs(x.data), (x, lambda g: g * np.sign(x.data)))


def tanh(x):
    out = np.tanh(x.data)
    return _result(out, (x, lambda g: g * (1 - out * out)))


@_guard
def sigmoid(x):
    e = np.exp(-np.abs(x.data))
    out = np.where(x.data >= 0, 1 / (1 + e), e / (1 + e))
    return _result(out, (x, lambda g: g * e / (1 + e) ** 2))


def relu(x):
    return _result(np.maximum(x.data, 0), (x, lambda g: g * (x.data > 0)))


def sin(x):
    return _result(np.sin(x.data), (x, lambda g: g * np.cos(x.data)))


def cos(x):
    return _result(np.cos(x.data), (x, lambda g: -g * np.sin(x.data)))


@_guard
def _reduce(x, axis, average):
    if axis is not None and (not _integer(axis) or not -x.data.ndim <= axis < x.data.ndim):
        raise ValueError(f"axis {axis} is out of bounds for shape {x.shape}")
    count = x.data.size if axis is None else x.shape[axis]

    def backward(g):
        if axis is not None:
            g = np.expand_dims(g, axis)
        return np.broadcast_to(g / count if average else g, x.shape)

    value = x.data.mean(axis=axis) if average else x.data.sum(axis=axis)
    return _result(value, (x, backward))


def mean(x, axis=None):
    return _reduce(x, axis, True)


def sum(x, axis=None):
    return _reduce(x, axis, False)


def _normalized(x, mask=None):
    if not x.shape:
        raise ValueError("expected at least one axis for class scores")
    # Exclude future positions from both the row maximum and denominator.
    scores = x.data if mask is None else np.where(mask, x.data, -np.inf)
    shifted = scores - scores.max(axis=-1, keepdims=True)
    weights = np.exp(shifted)
    total = weights.sum(axis=-1, keepdims=True)
    return shifted, weights / total, total


@_guard
def softmax(x, mask=None):
    _, p, _ = _normalized(x, mask)
    return _result(p, (x, lambda g: p * (g - (p * g).sum(axis=-1, keepdims=True))))


@_guard
def cross_entropy(logits, targets):
    """Mean cross-entropy of class distributions, with classes on the last axis."""
    if logits.shape != targets.shape:
        raise ValueError(f"cross_entropy expects equal shapes, got {logits.shape} and {targets.shape}")
    shifted, p, total = _normalized(logits)
    y = targets.data
    mass = y.sum(axis=-1, keepdims=True)
    if np.any(y < 0) or not np.allclose(mass, 1, rtol=1e-7, atol=1e-9):
        raise ValueError("cross_entropy targets must be non-negative and sum to 1 on the last axis")
    logp = shifted - np.log(total)
    loss = -(y * logp).sum(axis=-1).mean()
    return _result(loss, (logits, lambda g: g * (p * mass - y) / mass.size),
                   (targets, lambda g: -g * logp / mass.size))


def _token_ids(ids, vocab):
    if not _integer(vocab) or vocab <= 0:
        raise ValueError("vocabulary size must be a positive integer")
    if ids.requires_grad:
        raise ValueError("token IDs cannot require gradients, use detach first")
    if np.any(ids.data != np.trunc(ids.data)) or np.any(ids.data < 0) or np.any(ids.data >= vocab):
        raise ValueError(f"token IDs must be integers in [0, {vocab})")
    return ids.data.astype(np.intp)


def one_hot(ids, vocab):
    """Encode IDs without constructing an entire vocabulary-sized identity matrix."""
    indices = _token_ids(ids, vocab)
    out = np.zeros(check_shape(ids.shape + (vocab,)))
    np.put_along_axis(out, indices[..., None], 1.0, axis=-1)
    return _result(out)


def embedding(weights, ids):
    """Gather embedding rows. Repeated IDs contribute to the same row in reverse."""
    if len(weights.shape) != 2:
        raise ValueError("embedding expects a weight matrix of shape [vocabulary, width]")
    vocab, width = weights.shape
    check_shape(ids.shape + (width,))
    indices = _token_ids(ids, vocab)

    def scatter(g):
        grad = np.zeros(weights.shape)
        np.add.at(grad, indices, g)
        return grad

    return _result(weights.data[indices], (weights, scatter))


@_guard
def token_loss(logits, ids):
    """Mean cross-entropy from integer class IDs, without a dense target tensor."""
    if not logits.shape or logits.shape[:-1] != ids.shape:
        raise ValueError(f"token_loss expects logits shaped [*ids, vocabulary], "
                         f"got logits {logits.shape} and IDs {ids.shape}")
    indices = _token_ids(ids, logits.shape[-1])[..., None]
    shifted, p, total = _normalized(logits)
    chosen = np.take_along_axis(shifted, indices, axis=-1)
    loss = (np.log(total) - chosen).mean()
    if logits.requires_grad:
        np.put_along_axis(p, indices, np.take_along_axis(p, indices, axis=-1) - 1, axis=-1)
    return _result(loss, (logits, lambda g: p * (g / indices.size)))


@_guard
def layer_norm(x):
    """Normalize each last-axis row independently, without learned scale or bias."""
    if not x.shape:
        raise ValueError("layer_norm expects at least one axis")
    centered = x.data - x.data.mean(axis=-1, keepdims=True)
    scale = 1 / np.sqrt((centered * centered).mean(axis=-1, keepdims=True) + 1e-5)
    y = centered * scale

    def backward(g):
        projection = (g * y).mean(axis=-1, keepdims=True)
        return (g - g.mean(axis=-1, keepdims=True) - y * projection) * scale

    return _result(y, (x, backward))


def _swap_time_heads(x):
    return _result(x.data.swapaxes(1, 2), (x, lambda g: g.swapaxes(1, 2)))


@_guard
def causal_attention(q, k, v, heads):
    """Inclusive scaled dot-product attention on packed [batch, time, width] inputs."""
    if len(q.shape) != 3 or q.shape != k.shape or q.shape != v.shape:
        raise ValueError("causal_attention expects three matching [batch, time, width] tensors")
    batch, time, width = q.shape
    if not _integer(heads) or heads <= 0 or width % heads:
        raise ValueError(f"head count must be a positive integer dividing width {width}")
    heads = int(heads)
    depth = width // heads
    check_shape((batch, heads, time, time))

    def split(x):
        return _swap_time_heads(reshape(x, (batch, time, heads, depth)))

    scores = (split(q) @ transpose(split(k))) / math.sqrt(depth)
    mask = np.tri(time, dtype=bool)
    context = softmax(scores, mask) @ split(v)
    return reshape(_swap_time_heads(context), q.shape)


def graph(loss):
    """Return tracked nodes in postorder without consuming Python stack frames."""
    order, seen = [], set()
    stack = [(loss, False)] if loss.requires_grad else []
    while stack:
        node, done = stack.pop()
        if done:
            order.append(node)
        elif node not in seen:
            seen.add(node)
            stack.append((node, True))
            stack.extend((parent, False) for parent, _ in node._edges)
    return order


def leaves(loss):
    return [x for x in graph(loss) if not x._edges]


@_guard
def gradients(loss, inputs):
    """Compute scalar loss derivatives in input order. Disconnected inputs get zero."""
    if loss.shape:
        raise ValueError(f"expected a scalar loss, got shape {loss.shape}. Reduce it with mean or sum")
    inputs = tuple(inputs)
    order = graph(loss)
    # Only differentiate branches leading to requested inputs. For example,
    # d/dx of x**y with x negative and y integral needn't evaluate d/dy.
    requested = set(inputs)
    needed = requested.copy()
    for node in order:
        if any(parent in needed for parent, _ in node._edges):
            needed.add(node)
    grads = {loss: np.ones(())} if loss.requires_grad else {}
    for node in reversed(order):
        if node not in grads:
            continue
        g = grads[node]
        if node not in requested:
            del grads[node]
        for parent, pullback in node._edges:
            if parent not in needed:
                continue
            grad = _unbroadcast(np.asarray(pullback(g)), parent.shape)
            if parent in grads:
                grad = grads[parent] + grad
            _finite(grad, "gradient")
            grads[parent] = grad
    return [np.array(grads[x], copy=True) if x in grads else np.zeros(x.shape) for x in inputs]
