# Character decoder CPU benchmark

On one Apple Silicon Mac, PyTorch processed **1.85× as many training tokens per second** as Veyra. The Veyra worker used less peak resident memory. These results cover the small float64 workload in [gpt.vey](../examples/gpt.vey). They do not predict GPU performance, energy use, or performance on larger models.

| Median of three runs | Veyra | PyTorch |
| --- | ---: | ---: |
| Milliseconds per update | 7.393 | 3.995 |
| Training tokens per second | 8,656 | 16,021 |
| Peak process RSS, MiB | 97.3 | 276.6 |
| Model and loss source lines | 19 | 19 |

The three run means in milliseconds per update were 7.393, 7.985 and 6.838 for Veyra, and 3.939, 4.134 and 3.995 for PyTorch. Timing varies with system load.

## Reproduce

From the repository root on macOS or Linux, use a fresh virtual environment. PyTorch is optional and used only for this comparison.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install numpy==2.0.2 torch==2.8.0
.venv/bin/python benchmarks/compare.py
```

The recorded run used macOS arm64, Python 3.9.6, NumPy 2.0.2 and PyTorch 2.8.0. The [harness](../benchmarks/compare.py) requests one thread via the BLAS and OpenMP environment variables and sets both PyTorch thread pools to one. Actual library thread use was not independently measured. No energy measurement or privileged system profiling was performed.

## What the harness compares

- Both workers train the same two-block causal decoder with 1,000,000 parameters, four attention heads, width 200 and feed-forward width 832. Each update predicts 64 characters from four windows of length 16. Both use float64 model arithmetic, mean token cross-entropy and Adam with the example's cosine schedule.
- The Veyra worker runs the parsed training statements from the example. It saves the seed-0 initial arrays, encoded training data and post-initialization NumPy generator state for the [PyTorch worker](../benchmarks/torch_model.py). PyTorch uses its own layer normalization, scaled dot-product attention, cross-entropy, autograd and Adam. The harness verifies every sampled window offset and learning rate.
- Each trial starts a fresh process per implementation, alternating execution order across trials. Each process runs the first 45 updates of the original 240-step schedule. The first five warm up the optimizer and kernels. Wall time for the next 40 includes batch sampling, window construction, forward and backward passes, rate calculation and parameter updates. Imports, parsing, initialization, validation, logging and checkpoint I/O are outside the timer.
- Throughput divides timed training tokens by total timed seconds. Peak RSS comes from `getrusage` before exporting final weights. It includes interpreter and library overhead, setup and warmup. It does not isolate model memory.
- Source counts include function headers and nonblank physical lines in `block`, `forward` and `loss_at`. Comments and closing braces alone are excluded. Configuration, parameter creation, the training loop and the harness are outside this count. The counts describe these implementations only.

Across all three paired trials, the maximum absolute difference was **6.22 × 10⁻¹⁵** over the 45 batch losses and **2.56 × 10⁻¹³** across all weights after update 45. The harness fails if those differences exceed 10⁻⁶ and 10⁻⁵ respectively. This checks agreement only on the sampled updates.
