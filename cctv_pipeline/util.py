"""Shared helpers: hashing, JSON, subprocess errors, safe output folders."""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np


class PipelineError(RuntimeError):
    """An expected failure with a message the operator can act on."""


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(b) -> str:
    return hashlib.sha256(b).hexdigest()


def _default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_default) + "\n", encoding="utf-8")


def run(cmd, what, binary=False):
    """Run a command; raise PipelineError with stderr instead of failing silently."""
    try:
        p = subprocess.run(cmd, capture_output=True)
    except FileNotFoundError as e:
        raise PipelineError(f"{cmd[0]} is not installed (needed for: {what})") from e
    if p.returncode:
        raise PipelineError(f"{what} failed: {p.stderr.decode(errors='replace').strip()[-600:]}")
    return p.stdout if binary else p.stdout.decode(errors="replace")


def new_run_dir(path) -> Path:
    """Results never overwrite anything: a non-empty folder is refused."""
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise PipelineError(f"output folder is not empty, refusing to overwrite: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def environment() -> dict:
    env = {"python": sys.version.split()[0], "platform": platform.platform()}
    for m in ("numpy", "cv2", "torch", "spandrel", "onnxruntime"):
        try:
            env[m] = __import__(m).__version__
        except Exception:  # optional dependency missing or broken: record it
            env[m] = None
    try:
        env["ffmpeg"] = run(["ffmpeg", "-version"], "ffmpeg version").splitlines()[0]
    except PipelineError:
        env["ffmpeg"] = None
    return env
