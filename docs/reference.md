# Veyra 0.2 language reference

## Programs

A UTF-8 `.vey` file is a sequence of statements. End each statement with a newline, a semicolon, a closing brace or the end of the file. A newline continues an expression inside parentheses or brackets, after an operator or after the assignment sign. A `#` starts a line comment outside strings.

Names use ASCII letters, digits and underscores and may not start with a digit. Case matters. The reserved words are `let var param fn return if else for in step by using true false and or not`. Top-level declarations cannot reuse builtin names.

```veyra
fn distance(a, b) {
    let offset = a - b
    return sqrt(sum(offset ** 2))
}

let origin = [0, 0]
var farthest: [] = 0
let points: [2, 2] = [[3, 4], [-1, 1]]
for i in 0..len(points) {
    let d = distance(origin, points[i])
    if d > farthest {
        farthest = d
    }
}
print("Farthest", farthest)  # Farthest 5
```

- `let` creates an immutable binding. `var` allows later assignment with `=`. Tensors are immutable, so assignment always replaces a whole value.
- `param` creates a trainable top-level tensor. Its initializer is evaluated once and detached from any previous graph.
- Optional shape contracts on all three declarations are checked at initialization and reassignment. `[]` means scalar, `[3]` means vector, and `[2, 3]` means two rows of three. Dimensions must be positive integer literals.
- `if condition { ... } else { ... }` takes a boolean. The else branch is optional. `for i in start..end { ... }` evaluates integer bounds once, includes the start, excludes the end and increments by one. A descending range is empty.
- Each block introduces a lexical scope. The loop variable is immutable. A function sees global bindings and its arguments, independent of its caller's local names. Functions may mutate their own local variables. Assignment to a global from a function is prohibited.
- Functions are top-level declarations, available even before their definitions. Global values must be initialized before a function reads them. Arguments evaluate left to right. Functions may be passed as values, called recursively and returned. Falling off the end produces the unit value printed as `()`.
- The static pass checks syntax, duplicate declarations, names, assignment rules, statement placement and direct call arity. Indirect calls, types, shapes and numeric domains are checked at runtime.

## Values and operators

Numbers are finite float64 scalars. Examples include `4`, `.25` and `2.5e-3`. Boolean values are `true` and `false`. Single or double quotes delimit strings. Strings support escaped quotes, backslash, newline, carriage return and tab. Use `+` to concatenate two strings. Arrays of numbers or equal-shaped tensors construct rectangular tensors. Empty tensors are unsupported.

Operators from lowest to highest binding strength follow.

| Operators | Behavior |
| --- | --- |
| `or`, then `and` | Short-circuit boolean operations |
| `not` | Boolean negation |
| `== != < <= > >=` | Compare two scalars, two booleans or two strings. Combine comparisons with `and` |
| `+ -` | Addition and subtraction |
| `* / % @` | Elementwise product, division, remainder and matrix multiplication |
| Prefix `+ -` | Sign |
| `**` | Elementwise exponentiation, right associative |
| `f(x)`, `x[i, j]` | Call and zero-based indexing. Negative indices count from the end |

Elementwise arithmetic matches dimensions from the right. Sizes must agree or one size must be 1. Missing leading dimensions act as size 1. For example, adding a shape `[3]` to `[5, 3]` applies the same three offsets to every row. The `@` operator contracts the last left dimension with the second-to-last right dimension, broadcasting leading batch axes. Two vectors produce a scalar dot product. A single vector is temporarily promoted to a row on the left or a column on the right.

## Builtins

In this table, a trailing `...` denotes positional arguments and brackets around an argument denote an optional argument.

| Signature | Result |
| --- | --- |
| `zeros(dims...)`, `ones(dims...)`, `randn(dims...)` | Constant or independent standard normal values. No dimensions gives a scalar |
| `arange(n)` | Vector of the first n nonnegative integers, with n positive |
| `shape(x)`, `len(x)` | A printable, indexable shape, or the leading dimension. Apply len to a shape to get rank |
| `reshape(x, dims...)` | Reorganize the same number of elements in row-major order |
| `transpose(x)` | Swap the final two dimensions |
| `column(x, i)` | Column i of a matrix as a vector |
| `concat(x, y)` | Join along the first axis with matching trailing dimensions |
| `sum(x[, axis])`, `mean(x[, axis])` | Reduce all elements or remove one axis. Negative axes count from the end |
| `abs(x)`, `exp(x)`, `log(x)`, `sqrt(x)`, `sin(x)`, `cos(x)` | Elementwise functions with natural logarithms and radians |
| `tanh(x)`, `sigmoid(x)`, `relu(x)` | Elementwise activations |
| `softmax(x)`, `argmax(x)` | Final-axis probabilities or indices of the first maximum |
| `mse(x, y)` | Mean squared error over all elements, with equal shapes required |
| `cross_entropy(scores, targets)` | Mean loss from raw logits and matching nonnegative target distributions summing to 1 along the last axis |
| `grad(f, x)`, `detach(x)` | First derivative of a scalar-valued function, or a copy with gradient tracking stopped |
| `print(values...)`, `assert(condition[, message])` | Write one line or stop on a failed condition |
| `csv(path)` | Headerless numeric CSV as a matrix, with explicit read access |

## Text and transformer operations

| Signature | Behavior |
| --- | --- |
| `read_text(path)` | Read a UTF-8 `.txt` file under the script directory with `--allow-read`. Normalize newlines to LF. Limit of one million characters |
| `encode(text, alphabet)` | Map nonempty text to zero-based character IDs in the given nonempty alphabet. Each character in the alphabet must be unique |
| `decode(ids, alphabet)` | Convert one token ID or a vector of IDs back to text. Use the training alphabet in the same order |
| `len(text)` | Count Unicode code points |
| `slice(x, start, end)` | Nonempty first-axis slice. Bounds must satisfy `0 <= start < end <= len(x)` |
| `windows(x, starts, width)` | Gather fixed-width rows from a vector using a vector of zero-based offsets. All windows must fit. Overlapping windows accumulate gradients |
| `randint(low, high, n)` | A length-n vector of uniformly sampled integers including low and excluding high |
| `sample(scores, temperature)` | Sample an index from a vector of logits. Zero temperature selects the first maximum. Negative values fail |
| `embedding(weights, ids)` | Gather rows from a vocabulary-by-width matrix. Repeated tokens accumulate gradients on the same row |
| `one_hot(ids, vocab)` | Append a final axis of vocabulary size with a 1 at each token and zeros elsewhere |
| `layer_norm(x)` | Normalize the last axis using population variance plus 0.00001 before the square root. No affine parameters |
| `causal_attention(q, k, v, heads)` | Scaled dot-product attention on three matching batch-by-time-by-width tensors. Width must divide evenly into heads. Each query sees itself and earlier positions |
| `token_loss(logits, ids)` | Mean next-token cross-entropy using integer labels matching all logits axes except the final vocabulary axis |

Token IDs must be untracked integer-valued tensors within the vocabulary. Use `detach` to remove gradient tracking explicitly. Text encoding works on Unicode code points. It does not normalize equivalent spellings or perform subword tokenization. Use the same alphabet when loading weights. See [the transformer tutorial](gpt.md).

## Differentiation and training

```veyra
fn cost(x) { return sum(x ** 2) }
print(grad(cost, [2, -3]))  # [4., -6.]
param w = [2, -3]
for i in 0..50 {
    step cost(w) by 0.1 using adam
}
```

`grad` differentiates only with respect to the supplied argument. Constants produce zero. Its result is detached. Nested gradients, printing, random sampling and file reads are disallowed during this call. Only the executed branch contributes derivatives. Indices, comparison results, dimensions and argmax choices carry no derivative. The derivatives of absolute value and ReLU at zero are defined as zero. Differentiating square root at zero produces a numeric error. Remainder treats the floor quotient as locally constant.

`step loss by rate` requires a scalar loss connected to at least one current parameter, and a positive scalar rate. A step may appear in top-level loops or branches. It computes gradients from a single snapshot and commits all updates together. A failed update leaves both weights and optimizer moments unchanged. An old loss or cached intermediate referencing replaced weights cannot be reused. Recompute it inside the loop.

The default optimizer is SGD, equivalent to `using sgd`. Each connected parameter moves by minus the learning rate times its gradient. `using adam` keeps separate first and second moments for each connected parameter, with bias correction, decay rates 0.9 and 0.999 and epsilon 1e-8 outside the square root. An SGD update clears that parameter's Adam history. Disconnected parameters and their histories remain untouched.

## CLI and embedding

```sh
veyra -e 'print(grad(sin, 0))'
veyra --check examples/spiral.vey
veyra --seed 7 --budget 2000000 examples/spiral.vey
veyra --allow-read examples/sensors.vey
veyra --save weights.json examples/xor.vey
veyra --load weights.json examples/predict.vey
```

The default seed is 0. Each invocation uses its own random stream. Numeric results can vary slightly across hardware and library versions. Exit codes are 0 for success, 1 for program or file errors, 2 for invalid options and 130 on keyboard interrupt during execution.

`--allow-read` enables relative `.csv` and `.txt` paths under the source directory, or the working directory for inline programs. CSV files must be rectangular, UTF-8, finite numeric data, at most 16 MiB. Resolved paths outside that directory are rejected.

`--save` writes a JSON object with format `veyra-1` and a `parameters` object. It replaces the specified JSON file after successful execution. `--load` requires matching names and shapes. Initializers still run before the saved values are substituted. Checkpoints are limited to 64 MiB and contain only parameter values. They omit the program, optimizer moments and random state.

```python
from veyra import run, check, VeyraError

source = "param x = 3; step x ** 2 by 0.25; print(x)"
try:
    check(source)
    weights = run(source, seed=0, output=print)
    assert weights == {"x": 1.5}
except VeyraError as error:
    print(error.render(source))
```

The host can pass `filename`, `allow_read`, `budget`, and a `parameters` dictionary to `run`. The output callback receives one formatted string per print. Each run starts with fresh bindings. `check` returns the syntax tree and never executes the program.

## Guardrails

The default budget covers one million syntax node evaluations and loop iterations combined. Source limits are one million characters, 100,000 tokens and 96 levels of nesting. Function call depth is capped at 64 and deep expressions can reach the host stack limit earlier. Tensors have at most 16 axes and one million elements each. The combined parameter limit is two million elements. A single matrix product is limited to 100 million multiply-adds.

The runtime estimates retained storage for visible arrays of at least 512 bytes and stops above 128 MiB. Internal temporaries, optimizer state, Python objects and small arrays can consume additional memory. The budget counts expressions, so it cannot guarantee a wall-clock limit. Run only trusted code in this process. For untrusted inputs, enforce process isolation and OS-level resource limits externally.
