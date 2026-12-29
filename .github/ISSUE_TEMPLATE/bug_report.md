---
name: Bug report
about: Report an incorrect result, crash, or confusing diagnostic
title: "[Bug] "
---

<!-- Use synthetic data and redact personal paths. Contact a maintainer privately for sensitive security issues. -->

## What went wrong?

<!-- State what you expected and what actually happened. For numerical results include the expected value, how you calculated it and the difference you saw. -->

## Smallest program that reproduces it

```veyra
# Paste the relevant code here.
```

## How to run it

<!-- Include the exact command with flags and seed, or the Python call. If input files matter, give a tiny example or instructions for making one. -->

## Output or diagnostic

```text
Paste the relevant output here.
```

## Environment

- Veyra version or commit
- Python version, NumPy version and operating system
- Reproduction frequency, if intermittent

<!-- From your checkout run python -c "import platform, numpy, veyra; print(veyra.__version__, platform.python_version(), numpy.__version__, platform.system())" -->
