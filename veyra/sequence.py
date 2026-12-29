"""Character tokenization, minibatch windows and sampling."""

import numpy as np

from . import tensor as T


def encode(text, alphabet):
    verify_alphabet(alphabet)
    if not isinstance(text, str) or not text:
        raise ValueError("encode expects a nonempty string")
    T.check_shape((len(text),))
    lookup = {char: i for i, char in enumerate(alphabet)}
    try:
        return T.Tensor([lookup[char] for char in text])
    except KeyError as exc:
        raise ValueError(f"character {exc.args[0]!r} is missing from the alphabet") from None


def verify_alphabet(alphabet):
    if not isinstance(alphabet, str) or not alphabet or len(set(alphabet)) != len(alphabet):
        raise ValueError("expected a nonempty alphabet of distinct characters")


def decode(ids, alphabet):
    verify_alphabet(alphabet)
    if len(ids.shape) > 1:
        raise ValueError("decode expects a scalar or vector of token IDs")
    return "".join(alphabet[i] for i in T._token_ids(ids, len(alphabet)).flat)


def section(x, start, end):
    if not x.shape or not 0 <= start < end <= x.shape[0]:
        raise ValueError("slice expects 0 <= start < end <= leading dimension")

    def scatter(g):
        grad = np.zeros(x.shape)
        grad[start:end] = g
        return grad

    return T._result(x.data[start:end], (x, scatter))


def windows(x, starts, width):
    if len(x.shape) != 1 or len(starts.shape) != 1 or not 1 <= width <= x.shape[0]:
        raise ValueError("windows expects two vectors and a positive width within the data")
    T.check_shape((starts.shape[0], width))
    offsets = T._token_ids(starts, x.shape[0] - width + 1)
    indices = offsets[:, None] + np.arange(width)

    def scatter(g):
        grad = np.zeros(x.shape)
        np.add.at(grad, indices, g)
        return grad

    return T._result(x.data[indices], (x, scatter))


def sample(scores, temperature, rng):
    if len(scores.shape) != 1 or temperature < 0:
        raise ValueError("sample expects a vector of scores and nonnegative temperature")
    if temperature == 0:
        return T.Tensor(np.argmax(scores.data))
    # A negative overflow after centering denotes a probability rounded to zero.
    with np.errstate(over="ignore", under="ignore"):
        weights = np.exp((scores.data - scores.data.max()) / temperature)
    return T.Tensor(rng.choice(len(weights), p=weights / weights.sum()))
