"""Explicit, bounded text I/O. Checkpoints contain values only, never code."""

import csv
import io
import json
import os
from pathlib import Path
import tempfile

MAX_CSV = 16 * 1024 * 1024
MAX_SNAPSHOT = 64 * 1024 * 1024


def read_text(path, size):
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"expected a regular file: {path}")
    with path.open("rb") as f:
        raw = f.read(size + 1)
    if len(raw) > size:
        raise ValueError(f"{path.name} exceeds the {size} byte limit")
    return raw.decode("utf-8-sig")


def local_data(base, name, suffix, size):
    if not isinstance(name, str) or Path(name).is_absolute():
        raise ValueError("expected a relative filename")
    try:
        path = (base / name).resolve()
    except RuntimeError:
        raise ValueError("could not resolve data path") from None
    if base not in path.parents or path.suffix.lower() != suffix:
        raise ValueError(f"expected a {suffix} file inside the script directory")
    return read_text(path, size)


def read_csv(base, name, max_elements):
    reader = csv.reader(io.StringIO(local_data(base, name, ".csv", MAX_CSV)), strict=True)
    rows = []
    try:
        for i, row in enumerate(reader, 1):
            if not row or (rows and len(row) != len(rows[0])):
                raise ValueError(f"empty or ragged CSV row {i}")
            if i * len(row) > max_elements:
                raise ValueError("CSV exceeds tensor size limit")
            try:
                rows.append([float(cell) for cell in row])
            except ValueError:
                raise ValueError(f"expected a numeric CSV row at row {i}") from None
    except csv.Error as exc:
        raise ValueError(f"malformed CSV: {exc}") from None
    if not rows:
        raise ValueError("empty CSV file")
    return rows


def load_parameters(path):
    try:
        obj = json.loads(read_text(path, MAX_SNAPSHOT))
    except (RecursionError, json.JSONDecodeError):
        raise ValueError("invalid checkpoint JSON") from None
    if not isinstance(obj, dict) or obj.get("format") != "veyra-1" or not isinstance(obj.get("parameters"), dict):
        raise ValueError("expected a veyra-1 checkpoint")
    return obj["parameters"]


def save_parameters(path, values):
    path = Path(path)
    body = json.dumps({"format": "veyra-1", "parameters": values}, allow_nan=False)
    if len(body) + 1 > MAX_SNAPSHOT:
        raise ValueError("checkpoint exceeds size limit")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write((body + "\n").encode())
            f.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
