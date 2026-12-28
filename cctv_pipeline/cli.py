"""Command line: python -m cctv_pipeline <command>"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from . import config, registry
from .util import PipelineError, environment, write_json


def doctor():
    env, ok = environment(), True
    print(json.dumps(env, indent=1))
    for t in ("ffmpeg", "ffprobe"):
        if not shutil.which(t):
            ok = False
            print(f"MISSING  {t}")
    if env["torch"]:
        import torch
        if torch.cuda.is_available():
            g = torch.cuda.get_device_properties(0)
            free, total = torch.cuda.mem_get_info()
            print(f"OK       GPU {g.name}, {total / 2**30:.1f} GB, free {free / 2**30:.1f} GB, CUDA {torch.version.cuda}")
        else:
            print("INFO     no CUDA GPU: models run on the CPU (slow, fine for tests)")
    else:
        print("INFO     PyTorch is not installed: extraction, tracking and light correction work, models do not")
    for n in registry.MODELS:
        try:
            registry.locate(n)
            print(f"OK       {n}: checksum {'verified' if registry.spec(n)['sha256'] else 'NOT KNOWN (recorded per run)'}")
        except PipelineError as e:
            print(f"INFO     {n}: {str(e).split('. ')[0]}")
    return 0 if ok else 1


def bench(names, size, device, out):
    from .models import Restorer
    res = {}
    for n in names:
        rt = dict(config.DEFAULTS["runtime"], device=device, batch=1)
        try:
            R = Restorer(n, rt)
            s = 512 if R.face else size
            x = np.random.default_rng(0).random((s, s, 3), np.float32)
            R([x])  # warm-up
            R.stats["seconds"] = 0
            t = time.time()
            R([x])
            res[n] = {"input_px": s, "seconds": round(time.time() - t, 3), **{k: R.stats[k] for k in ("device", "dtype", "peak_vram_mb")}}
        except PipelineError as e:
            res[n] = {"error": str(e)}
        print(n, res[n], flush=True)
    if out:
        write_json(out, {"environment": environment(), "results": res})
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(prog="cctv_pipeline", description=__doc__)
    s = p.add_subparsers(dest="cmd", required=True)
    r = s.add_parser("run", help="full pipeline on one file or on every video in a folder")
    r.add_argument("input")
    r.add_argument("--out", required=True)
    r.add_argument("--config")
    r.add_argument("--device", choices=["auto", "cpu", "cuda"])
    r.add_argument("--start", type=int)
    r.add_argument("--end", type=int)
    r.add_argument("--roi", help="frame,x,y,w,h of a head you can see")
    r.add_argument("--lpips", action="store_true")
    q = s.add_parser("probe", help="measured facts about a recording")
    q.add_argument("input")
    e = s.add_parser("extract", help="bit-exact frames with ids and timestamps")
    e.add_argument("input")
    e.add_argument("--out", required=True)
    e.add_argument("--frames", required=True, help="e.g. 100-120,250 or 0-500:25 (step)")
    s.add_parser("doctor", help="check tools, GPU and weights")
    f = s.add_parser("fetch-weights", help="download verified weights")
    f.add_argument("names", nargs="*")
    f.add_argument("--all", action="store_true")
    b = s.add_parser("bench", help="time and memory per model on this machine")
    b.add_argument("names", nargs="*")
    b.add_argument("--size", type=int, default=160)
    b.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    b.add_argument("--out")
    a = p.parse_args(argv)
    try:
        if a.cmd == "run":
            from .runner import run_many
            o = {}
            if a.device:
                o["runtime"] = {"device": a.device}
            sel = {k: v for k, v in (("start", a.start), ("end", a.end)) if v is not None}
            if sel:
                o["select"] = sel
            if a.roi:
                try:
                    o["face"] = {"roi": dict(zip(("frame", "x", "y", "w", "h"), (int(v) for v in a.roi.split(",")), strict=True))}
                except ValueError as x:
                    raise PipelineError("--roi must be five integers: frame,x,y,w,h") from x
            cfg = config.load(a.config, o)
            cfg["_lpips"] = a.lpips
            res = run_many(a.input, a.out, cfg)
            print(json.dumps(res, indent=1, ensure_ascii=False))
            return 1 if any(str(v).startswith("FAILED") for v in res.values()) else 0
        if a.cmd == "probe":
            from .probe import probe
            print(json.dumps(probe(a.input)[0], indent=2))
        elif a.cmd == "extract":
            from .frames import decide_color, extract, read
            from .probe import probe
            from .util import new_run_dir
            info, rows = probe(a.input)
            w = parse_frames(a.frames)
            col = decide_color(info, list(read(a.input, info["width"], info["height"], wanted=w[:5])), config.DEFAULTS["color"])
            t = extract(a.input, info, rows, col, new_run_dir(a.out), w)
            write_json(Path(a.out) / "probe.json", info | {"color": col})
            print(f"{len(t)} frames written, bit-exact copy verified")
        elif a.cmd == "doctor":
            return doctor()
        elif a.cmd == "fetch-weights":
            names = list(registry.MODELS) if a.all else a.names
            if not names:
                raise PipelineError("name at least one model, or use --all")
            print("\n".join(registry.fetch(names)))
        elif a.cmd == "bench":
            return bench(a.names or [n for n, m in registry.MODELS.items() if m["family"] not in ("detector", "parsing")], a.size, a.device, a.out)
    except PipelineError as x:
        print(f"ERROR: {x}", file=sys.stderr)
        return 2
    return 0


def parse_frames(text):
    out = []
    try:
        for part in text.split(","):
            rng, _, step = part.partition(":")
            a, _, b = rng.partition("-")
            out += range(int(a), int(b or a) + 1, int(step or 1))
    except ValueError as x:
        raise PipelineError(f"cannot read frame list '{text}'") from x
    return sorted(set(out))
