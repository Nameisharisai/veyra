"""Compare the first training steps of examples/gpt.vey in isolated CPU workers."""

import inspect
import json
import math
import os
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PROGRAM = ROOT / "examples" / "gpt.vey"
WARMUP, MEASURED, REPEATS = 5, 40, 3
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS")


def lines(source):
    return sum(bool(s) and not s.startswith("#") and s != "}"
               for s in map(str.strip, source.splitlines()))


def setup_veyra():
    from veyra import check
    from veyra.runtime import Binding, Runtime
    source = PROGRAM.read_text(encoding="utf-8")
    tree = check(source)
    loop, = [n for n in tree if n.kind == "for"]
    runtime = Runtime(str(PROGRAM), 0, True, print, 1_000_000, None)
    count = 0
    for node in tree[:tree.index(loop)]:
        if node.kind == "fn":
            runtime.globals[node.value[0]] = Binding(node)
            count += lines(source.split("fn " + node.value[0] + "(")[1].split("\n}")[0])
        elif node.kind != "expr":  # omit validation and printing
            runtime.evaluate(node)
    body = loop.children[2].children
    if [n.kind for n in body] != ["let", "let", "let", "step", "if"]:
        raise RuntimeError("gpt.vey changed, review benchmark boundaries")
    return runtime, body[:-1], count


def run_veyra(path):
    from veyra.runtime import Binding, Tensor
    runtime, body, count = setup_veyra()
    def get(name):
        return runtime.lookup(name).value.data

    weights = {key: b.value.data for key, b in runtime.params.items()}
    if sum(w.size for w in weights.values()) != 1_000_000:
        raise RuntimeError("unexpected parameter count")
    np.savez(path / "initial.npz", **weights)
    del weights
    np.save(path / "train.npy", get("train"))
    state = dict(rng=runtime.rng.bit_generator.state, heads=int(get("heads")),
                 steps=int(get("steps")), context=int(get("context")))
    (path / "state.json").write_text(json.dumps(state))

    def step(i):
        scope = {"i": Binding(Tensor(i))}
        runtime.execute(body, scope)
        return tuple(scope[key].value.data for key in ("loss", "starts", "rate"))

    def final():
        return {key: b.value.data for key, b in runtime.params.items()}
    return measure("veyra", path, step, final, count, state["context"])


def run_torch(path):
    import torch
    from torch_model import block, forward, loss_at
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    state = json.loads((path / "state.json").read_text())
    rng = np.random.default_rng()
    rng.bit_generator.state = state["rng"]
    train = torch.from_numpy(np.load(path / "train.npy").astype(np.int64))
    with np.load(path / "initial.npz") as initial:
        weights = {k: torch.from_numpy(initial[k]).requires_grad_() for k in initial.files}
    opt = torch.optim.Adam(weights.values(), lr=0.0017, betas=(0.9, 0.999), eps=1e-8)
    count = sum(lines(inspect.getsource(fn)) for fn in (block, forward, loss_at))

    def step(i):
        opt.zero_grad(set_to_none=True)
        starts = rng.integers(0, len(train) - state["context"], size=4)
        loss = loss_at(train, starts, weights, state["heads"])
        rate = 0.0002 + 0.0008 * (1 + math.cos(3.14159265 * i / state["steps"]))
        opt.param_groups[0]["lr"] = rate
        loss.backward()
        opt.step()
        return loss.detach(), starts, rate

    def final():
        return {k: v.detach().numpy() for k, v in weights.items()}
    report = measure("torch", path, step, final, count, state["context"])
    report["torch_version"] = torch.__version__
    return report


def measure(name, path, step, final, count, context):
    times, losses, batches, rates = [], [], [], []
    for i in range(WARMUP + MEASURED):
        start = time.perf_counter_ns()
        loss, indices, rate = step(i)
        elapsed = time.perf_counter_ns() - start
        losses.append(float(loss))
        batches.append(indices.tolist())
        rates.append(float(rate))
        if i >= WARMUP:
            times.append(elapsed)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss = peak / (1024 ** 2 if sys.platform == "darwin" else 1024)
    np.savez(path / (name + ".npz"), **final())
    ms = statistics.mean(times) / 1e6
    return dict(ms=ms, tokens_s=1000 * len(indices) * context / ms, peak_mib=rss,
                model_lines=count, loss=losses, batch=batches, rate=rates)


def main():
    env = dict(os.environ, **{name: "1" for name in THREAD_VARS})
    reports = {"veyra": [], "torch": []}
    errors = []
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)
        for trial in range(REPEATS):
            for name in ("veyra", "torch") if trial % 2 == 0 else ("torch", "veyra"):
                data = subprocess.check_output([sys.executable, __file__, name, folder], env=env)
                reports[name].append(json.loads(data))
            a, b = [r[-1] for r in reports.values()]
            np.testing.assert_array_equal(a["batch"], b["batch"])
            np.testing.assert_allclose(a["rate"], b["rate"], rtol=1e-14)
            np.testing.assert_allclose(a["loss"], b["loss"], rtol=0, atol=1e-6)
            with np.load(path / "veyra.npz") as x, np.load(path / "torch.npz") as y:
                diff = max(float(np.abs(x[k] - y[k]).max()) for k in x)
                if not diff <= 1e-5:
                    raise RuntimeError(f"parameter disagreement: {diff}")
            errors.append((max(abs(x-y) for x,y in zip(a["loss"], b["loss"])), diff))
    print(platform.system(), platform.machine(), platform.python_version(), np.__version__,
          reports["torch"][0]["torch_version"])
    for name, runs in reports.items():
        print(name, "model lines", runs[0]["model_lines"])
        for key in ("ms", "tokens_s", "peak_mib"):
            values = [r[key] for r in runs]
            print(key, values, "median", statistics.median(values))
        print("first/last loss", runs[0]["loss"][0], runs[0]["loss"][-1])
    print("max absolute errors (loss, final weight)", *map(max, zip(*errors)))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    else:
        worker = {"veyra": run_veyra, "torch": run_torch}[sys.argv[1]]
        print(json.dumps(worker(Path(sys.argv[2]))))
