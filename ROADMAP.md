# Veyra roadmap

Veyra aims to make training code readable and numerical behavior easy to inspect. The first benchmark workload is a character-level transformer. Regression and classification examples remain part of the test suite.

## Shipped in 0.2.0

- Reverse-mode differentiation, tensor shape contracts, SGD and Adam.
- Embeddings, layer normalization, causal multi-head attention and sparse token loss.
- Character encoding, seeded minibatches, training, JSON weight checkpoints and sampling.
- A CPU comparison with PyTorch using the same model weights and minibatches.

## Next experiments

1. **Compile-time shape diagnostics.** Infer shapes for literals, matrix products and common reductions. Show both input shapes and the source location before performing any work when dimensions are known. Preserve runtime checks for dynamic inputs.
2. **Reusable model definitions.** Design local modules so training and generation can share one model file. Specify name resolution, import cycles and file access before adding syntax.
3. **Resumable training.** Version the checkpoint format to include optimizer state, update count and random state. Verify that resuming yields the same next update as uninterrupted training.
4. **Native execution.** Prototype a Rust tensor backend with a small operator surface. Require gradient parity and end-to-end measurements against the existing implementation before replacing any default.

## Longer-term research

Evaluate a typed intermediate representation, MLIR or LLVM lowering, mixed precision, Metal and CUDA backends, larger tokenizers and distributed execution. These directions depend on reproducibility, hardware access and benchmark evidence. No release dates are promised.

Use a [proposal](https://github.com/moitrasayan007/veyra/issues/new/choose) to discuss an experiment. Include a minimal program, expected behavior and a way to measure whether the change helps.
