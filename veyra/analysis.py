"""A lexical name and arity pass. This pass never runs user code."""

from .errors import VeyraError

# Inclusive min and max argument counts. None means variadic.
ARITIES = {
    name: (1, 1) for name in (
        "exp log sqrt abs tanh sigmoid relu sin cos transpose softmax "
        "argmax shape len csv detach arange layer_norm read_text"
    ).split()
}
ARITIES.update({
    "encode": (2, 2), "decode": (2, 2), "sample": (2, 2),
    "slice": (3, 3), "windows": (3, 3), "randint": (3, 3),
    "embedding": (2, 2), "token_loss": (2, 2), "one_hot": (2, 2),
    "causal_attention": (4, 4),
    "mean": (1, 2), "sum": (1, 2), "assert": (1, 2),
    "grad": (2, 2), "cross_entropy": (2, 2), "mse": (2, 2),
    "column": (2, 2), "concat": (2, 2), "reshape": (1, 17), "print": (0, None),
    "zeros": (0, 16), "ones": (0, 16), "randn": (0, 16),
})


def fail(node, message):
    raise VeyraError(message, node.line, node.col)


def check_arity(node, name, count, limits):
    low, high = limits
    if count < low or (high is not None and count > high):
        expected = str(low) if low == high else (
            f"at least {low}" if high is None else f"{low} to {high}")
        fail(node, f"{name} expects {expected} arguments, got {count}")


def validate(tree):
    globals_ = {name: ("builtin", limits) for name, limits in ARITIES.items()}
    scopes = [globals_]

    def define(node, name, kind, limits=None):
        if name in scopes[-1]:
            fail(node, f"'{name}' is already defined in this scope")
        scopes[-1][name] = kind, limits

    def resolve(node, name):
        for scope in reversed(scopes):
            if name in scope:
                return scope[name]
        fail(node, f"undefined name '{name}'")

    def expression(node):
        if node.kind == "name":
            resolve(node, node.value)
        if node.kind == "call" and node.children[0].kind == "name":
            name = node.children[0].value
            _, limits = resolve(node.children[0], name)
            if limits:
                check_arity(node, name, len(node.children) - 1, limits)
        for child in node.children:
            expression(child)

    def statements(body, in_fn=False):
        for node in body:
            k, v, children = node.kind, node.value, node.children
            if k == "fn":
                if len(scopes) != 1:
                    fail(node, "functions must be declared at the top level")
                continue
            if k in ("let", "var", "param"):
                if k == "param" and len(scopes) != 1:
                    fail(node, "parameters must be declared at the top level")
                expression(children[0])
                define(node, v, k)
            elif k == "set":
                kind, _ = resolve(node, v)
                if kind != "var":
                    hint = "use 'step' to update a parameter" if kind == "param" else "declare it with 'var' to allow assignment"
                    fail(node, f"cannot assign to '{v}', {hint}")
                if in_fn and not any(v in s for s in scopes[1:]):
                    fail(node, "functions cannot assign to globals")
                expression(children[0])
            elif k == "if":
                expression(children[0])
                for block in children[1:]:
                    scopes.append({})
                    statements(block.children, in_fn)
                    scopes.pop()
            elif k == "for":
                expression(children[0])
                expression(children[1])
                scopes.append({v: ("counter", None)})
                statements(children[2].children, in_fn)
                scopes.pop()
            else:
                if k == "return" and not in_fn:
                    fail(node, "return outside a function")
                if k == "step" and in_fn:
                    fail(node, "use 'step' outside functions")
                for child in children:
                    expression(child)

    # Functions are hoisted and can call each other. Initializers run in order.
    for node in tree:
        if node.kind == "fn":
            name, args = node.value
            define(node, name, "fn", (len(args), len(args)))
    statements(tree)
    for node in tree:
        if node.kind == "fn":
            scopes.append({a: ("arg", None) for a in node.value[1]})
            statements(node.children, True)
            scopes.pop()
