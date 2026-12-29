# Release notes

## 0.2.0 · First public preview

Created by [Sayan Kumar Moitra](https://github.com/moitrasayan007).

- Train a [million-parameter character transformer](docs/gpt.md) on an included text corpus. Save the learned weights and generate text with a second program.
- Use causal multi-head attention, embeddings, layer normalization, one-hot encoding and token cross-entropy with reverse-mode derivatives for differentiable inputs.
- Encode and decode characters, select overlapping windows and sample with a seed and temperature.
- Compare training behavior against [PyTorch on CPU](docs/benchmarks.md).
- Get syntax highlighting, training snippets and [contributor instructions](CONTRIBUTING.md).

**Compatibility.** The new builtins reserve additional global names, including `sample`. Rename any matching top-level definitions. The spiral example now uses `sample_spirals`. The existing JSON weight format is unchanged. The `--allow-read` option now grants access to local text files in addition to CSV files.

## 0.1.0 · Local prototype

Introduced the parser, lexical checks, interpreter, differentiable CPU tensor engine, shape contracts, SGD, Adam, weight checkpoints and examples for regression and classification.
