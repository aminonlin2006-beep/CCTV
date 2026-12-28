"""Measured cost of one model on this machine: seconds, GFLOPs, extra RAM (upper bound for tensors). python benchmarks/cost.py MODEL OUT.json [PX]"""
import json
import resource
import sys

import numpy as np
from torch.utils.flop_counter import FlopCounterMode

from cctv_pipeline import config
from cctv_pipeline.models import Restorer

name, out, px = sys.argv[1], sys.argv[2], int((sys.argv + [128])[3])
R = Restorer(name, config.DEFAULTS["runtime"] | {"device": "cpu", "batch": 1, "threads": 2})
px = 512 if R.face else px
rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
a = rss()
x = np.random.default_rng(0).random((px, px, 3), np.float32)
R([x])
mem, sec = rss() - a, R.stats["seconds"]
with FlopCounterMode(display=False) as f:
    R([x])
r = {"model": name, "input_px": px, "cpu_seconds_2_threads": round(sec, 2), "gflops_2x_macs": round(f.get_total_flops() / 1e9, 1), "extra_ram_mb_float32": round(mem),
     "weights_mb_float32": round(sum(p.numel() for p in R.m.model.parameters()) * 4 / 2**20)}
json.dump(r, open(out, "w"), indent=1)
print(json.dumps(r))
