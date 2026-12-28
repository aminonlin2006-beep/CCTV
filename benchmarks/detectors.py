"""Compare face detectors on the project's own CAM3 material. Usage: python benchmarks/detectors.py SEGMENT_DIR DETECTOR OUT.json
Head positions come from the tracker seeded by hand, so a hit means: a detection centre falls inside the known head box."""
import json
import sys
import time

import numpy as np

from cctv_pipeline import detect, track
from cctv_pipeline.frames import read, to_rgb

seg, name, out = sys.argv[1:4]
COL = {"range": "full", "matrix": "bt601"}
# clip, first, last, seed frame, seed box
SETS = {"profile_01-56-33": ("cam3_0155_01", 926, 956, 947, (1010, 755, 62, 70)), "ear_01-56-37": ("cam3_0155_01", 1018, 1040, 1033, (1000, 762, 62, 70)),
        "close_hand_over_eyes_01-50-21": ("cam3_0150_00", 534, 547, 542, (1625, 925, 120, 140))}
D, res = detect.DETECTORS[name](0.3), {"detector": name}
im = lambda f, b=None: np.clip(to_rgb(f, COL, b), 0, 1)
for k, (clip, a, b, seed, box) in SETS.items():
    fr = list(read(f"{seg}/{clip}.mkv", 1920, 1080, a, b))
    path = track.follow(fr, seed - a, box)
    r = {"frames": 0}
    for f in fr[::3]:
        if f.index not in path:
            continue
        cx, cy, _ = path[f.index]
        r["frames"] += 1
        x, y = int(np.clip(cx - 160, 0, 1600)), int(np.clip(cy - 160, 0, 760))
        for up in (1, 2, 4):
            t = time.time()
            hit = [d["score"] for d in detect.scaled(D, im(f, (x, y, 320, 320)), up, (x, y))
                   if abs(d["box"][0] + d["box"][2] / 2 - cx) < box[2] / 2 and abs(d["box"][1] + d["box"][3] / 2 - cy) < box[3] / 2 and d["box"][2] < 2.5 * box[2]]
            q = r.setdefault(f"x{up}", {"hits_0.5": 0, "hits_0.3": 0, "best": 0, "sec": 0})
            q["hits_0.5"] += max(hit, default=0) >= 0.5
            q["hits_0.3"] += bool(hit)
            q["best"] = round(max([q["best"], *hit]), 3)
            q["sec"] = round(q["sec"] + time.time() - t, 2)
    res[k] = r
t, fa, n = time.time(), 0, 0
for f in read(f"{seg}/cam3_0155_01.mkv", 1920, 1080, 0, 800, 200):  # nobody in view
    fa += sum(d["score"] >= 0.5 for d in D.detect(im(f)))
    n += 1
res["empty_full_frames"] = {"frames": n, "false_alarms_0.5": fa, "sec_per_frame": round((time.time() - t) / n, 2)}
json.dump(res, open(out, "w"), indent=1)
print(json.dumps(res))
