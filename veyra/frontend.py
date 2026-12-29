"""Veyra source text to a small, immutable, source-located syntax tree."""

import math
import re
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

from .errors import VeyraError


MAX_SOURCE_CHARS = 1_000_000
MAX_TOKENS = 100_000
MAX_DEPTH = 96
MAX_RANK = 16


@dataclass(frozen=True)
class Node:
    kind: str
    line: int
    col: int
    value: Any = None
    children: Tuple["Node", ...] = ()
    shape: Optional[Tuple[int, ...]] = None


@dataclass(frozen=True)
class _Token:
    kind: str
    line: int
    col: int
    value: Any = None

    def node(self, kind, value=None, children=(), shape=None):
        return Node(kind, self.line, self.col, value, tuple(children), shape)

    def error(self, message):
        raise VeyraError(message, self.line, self.col)


_KEYWORDS = frozenset(
    "let var param fn return if else for in step by using true false and or not".split()
)
_NAME = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")
# Leave both dots in 0..10 for the range operator.
_NUMBER = re.compile(r"(?:[0-9]+(?:\.(?!\.)[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_ESCAPES = {"n": "\n", "r": "\r", "t": "\t", "\\": "\\", "'": "'", '"': '"'}
_PAIRS = {"..", "**", "==", "!=", "<=", ">="}
_SINGLE = "+-*/%@<>=()[]{},;:"


def _string(source, start, line, col):
    quote = source[start]
    chars = []
    i = start + 1
    while i < len(source) and source[i] != "\n":
        char = source[i]
        if char == quote:
            return "".join(chars), i + 1
        if char == "\\":
            i += 1
            if i >= len(source) or source[i] == "\n":
                break
            if source[i] not in _ESCAPES:
                raise VeyraError("Unknown escape sequence " + repr(source[i - 1:i + 1]),
                                 line, col + i - start - 1)
            char = _ESCAPES[source[i]]
        chars.append(char)
        i += 1
    raise VeyraError("Unterminated string", line, col)


def _lex(source: str) -> List[_Token]:
    if len(source) > MAX_SOURCE_CHARS:
        raise VeyraError(f"Source exceeds {MAX_SOURCE_CHARS:,} characters", 1, 1)
    source = source.replace("\r\n", "\n").replace("\r", "\n")
    tokens = []
    i, line, start, grouping = 0, 1, 0, 0
    while i < len(source):
        char = source[i]
        col = i - start + 1
        if char in " \t":
            i += 1
            continue
        if char == "#":
            end = source.find("\n", i)
            i = len(source) if end == -1 else end
            continue
        if char == "\n":
            i += 1
            start = i
            line += 1
            if grouping:
                continue
            token = _Token("\n", line - 1, col)
        elif char in ("'", '"'):
            value, i = _string(source, i, line, col)
            token = _Token("string", line, col, value)
        elif match := _NAME.match(source, i):
            value = match.group()
            token = _Token(value if value in _KEYWORDS else "name", line, col, value)
            i = match.end()
        elif match := _NUMBER.match(source, i):
            i = match.end()
            if _NAME.match(source, i) or (source.startswith(".", i) and not source.startswith("..", i)):
                raise VeyraError("Invalid number", line, col)
            value = match.group()
            if not math.isfinite(float(value)):
                raise VeyraError("Number is outside the finite range", line, col)
            token = _Token("number", line, col, value)
        elif source[i:i + 2] in _PAIRS:
            token = _Token(source[i:i + 2], line, col)
            i += 2
        elif char in _SINGLE:
            if char in "([":
                grouping += 1
            elif char in ")]":
                grouping = max(0, grouping - 1)
            token = _Token(char, line, col)
            i += 1
        else:
            raise VeyraError(f"Unexpected character {char!r}", line, col)
        if len(tokens) >= MAX_TOKENS:
            token.error(f"Source exceeds {MAX_TOKENS:,} tokens")
        tokens.append(token)
    tokens.append(_Token("EOF", line, i - start + 1))
    return tokens


_COMPARISONS = {"==", "!=", "<", ">", "<=", ">="}
_PRECEDENCE = {
    "or": 10, "and": 20,
    **{op: 30 for op in _COMPARISONS},
    "+": 40, "-": 40,
    "*": 50, "/": 50, "%": 50, "@": 50,
    "**": 70,
}
_PREFIX = {"not": 25, "-": 60, "+": 60}
_ENDS = {"\n", ";", "}", "EOF"}


def _guard_depth(depth, location):
    if depth > MAX_DEPTH:
        raise VeyraError(f"Nesting exceeds {MAX_DEPTH} levels", location.line, location.col)


class _Parser:
    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0

    @property
    def current(self):
        return self.tokens[self.pos]

    def take(self, kind, message=None):
        token = self.current
        if token.kind != kind:
            token.error(message or f"Expected {kind!r}")
        self.pos += 1
        return token

    def skip_lines(self):
        while self.current.kind == "\n":
            self.pos += 1

    def statements(self, depth=0):
        body = []
        while self.current.kind not in ("EOF", "}"):
            if self.current.kind in (";", "\n"):
                self.pos += 1
                continue
            body.append(self.statement(depth))
            if self.current.kind not in _ENDS:
                self.current.error("Expected a newline or ';' between statements")
        return body

    def block(self, depth):
        self.skip_lines()
        opening = self.take("{", "Expected '{' to begin a block")
        _guard_depth(depth, opening)
        body = self.statements(depth)
        self.take("}", f"Expected '}}' to close the block on line {opening.line}")
        return opening.node("block", children=body)

    def shape(self):
        self.take(":")
        self.take("[", "Expected '[' to begin a shape contract")
        dims = []
        while self.current.kind != "]":
            if len(dims) >= MAX_RANK:
                self.current.error(f"A shape can have at most {MAX_RANK} dimensions")
            message = "Expected a positive integer literal for each shape dimension"
            dim = self.take("number", message)
            digits = dim.value.lstrip("0")
            if not digits or not digits.isdigit():
                dim.error(message)
            dims.append(int(digits))
            if self.current.kind != ",":
                break
            self.pos += 1
        self.take("]", "Expected ',' or ']' after a shape dimension")
        return tuple(dims)

    def statement(self, depth):
        token = self.current
        kind = token.kind
        if kind in ("let", "var", "param") or (
            kind == "name" and self.tokens[self.pos + 1].kind == "="
        ):
            if kind == "name":
                kind = "set"
            else:
                self.pos += 1
            name = self.take("name", "Expected a binding name").value
            shape = self.shape() if kind != "set" and self.current.kind == ":" else None
            self.take("=", "Expected '=' after the binding name")
            self.skip_lines()
            return token.node(kind, name, (self.expr(depth),), shape)
        if kind == "fn":
            self.pos += 1
            name = self.take("name", "Expected a function name").value
            self.take("(")
            args = {}
            while self.current.kind != ")":
                arg = self.take("name", "Expected an argument name")
                if arg.value in args:
                    arg.error(f"Duplicate argument {arg.value!r}")
                args[arg.value] = None
                if self.current.kind != ",":
                    break
                self.pos += 1
            self.take(")", "Expected ',' or ')' after argument")
            body = self.block(depth + 1)
            return token.node("fn", (name, tuple(args)), body.children)
        if kind == "return":
            self.pos += 1
            return token.node("return", children=(self.expr(depth),))
        if kind == "if":
            self.pos += 1
            parts = [self.expr(depth), self.block(depth + 1)]
            # Newlines still terminate this statement if no else follows.
            end = self.pos
            self.skip_lines()
            if self.current.kind == "else":
                self.pos += 1
                parts.append(self.block(depth + 1))
            else:
                self.pos = end
            return token.node("if", children=parts)
        if kind == "for":
            self.pos += 1
            name = self.take("name", "Expected a loop variable").value
            self.take("in")
            start = self.expr(depth)
            self.take("..", "Expected '..' between loop bounds")
            self.skip_lines()
            stop = self.expr(depth)
            return token.node("for", name, (start, stop, self.block(depth + 1)))
        if kind == "step":
            self.pos += 1
            loss = self.expr(depth)
            self.take("by", "Expected 'by' followed by the learning rate")
            self.skip_lines()
            rate = self.expr(depth)
            optimizer = None
            if self.current.kind == "using":
                self.pos += 1
                method = self.take("name", "Expected 'adam' or 'sgd' after 'using'")
                if method.value not in ("adam", "sgd"):
                    method.error("Expected 'adam' or 'sgd' after 'using'")
                optimizer = method.value
            return token.node("step", optimizer, (loss, rate))
        return token.node("expr", children=(self.expr(depth),))

    def series(self, close, depth):
        items = []
        while self.current.kind != close:
            items.append(self.expr(depth))
            if self.current.kind != ",":
                break
            self.pos += 1
        self.take(close, f"Expected ',' or {close!r} after expression")
        return items

    def expr(self, depth, minimum=0):
        """Parse prefixes, then consume postfix and infix operators by binding power."""
        token = self.current
        _guard_depth(depth, token)
        kind = token.kind
        if kind in ("number", "string", "name"):
            self.pos += 1
            left = token.node(kind, float(token.value) if kind == "number" else token.value)
        elif kind in ("true", "false"):
            self.pos += 1
            left = token.node("bool", kind == "true")
        elif kind == "(":
            self.pos += 1
            left = self.expr(depth + 1)
            self.take(")", f"Expected ')' to close '(' on line {token.line}")
        elif kind == "[":
            self.pos += 1
            left = token.node("array", children=self.series("]", depth + 1))
        elif kind in _PREFIX:
            self.pos += 1
            self.skip_lines()
            left = token.node("unary", kind, (self.expr(depth + 1, _PREFIX[kind]),))
        else:
            token.error("Expected an expression")

        compared = False
        chain = 0
        while True:
            op = self.current
            kind = op.kind
            power = _PRECEDENCE.get(kind, -1)
            if kind not in ("(", "[") and power < minimum:
                return left
            chain += 1
            _guard_depth(depth + chain, op)
            self.pos += 1
            if kind == "(":
                args = self.series(")", depth + 1)
                left = op.node("call", children=(left, *args))
            elif kind == "[":
                if self.current.kind == "]":
                    self.current.error("Expected at least one index")
                indices = self.series("]", depth + 1)
                left = op.node("index", children=(left, *indices))
            else:
                if kind in _COMPARISONS and compared:
                    op.error("Use 'and' to combine comparisons")
                compared = kind in _COMPARISONS
                self.skip_lines()
                # Only exponentiation binds to an equal-precedence right operand.
                right = self.expr(depth + 1, power if kind == "**" else power + 1)
                left = op.node("binary", kind, (left, right))


def parse(source: str) -> List[Node]:
    """Parse one program. All source locations are one-based."""
    parser = _Parser(_lex(source))
    body = parser.statements()
    parser.take("EOF", "Unexpected '}' outside a block")

    # Mixed left- and right-associative chains can build a deeper tree than
    # the recursion depth of the parser. Enforce the same limit for visitors.
    pending = [(node, 0) for node in body]
    while pending:
        node, depth = pending.pop()
        _guard_depth(depth, node)
        pending.extend((child, depth + 1) for child in node.children)
    return body
