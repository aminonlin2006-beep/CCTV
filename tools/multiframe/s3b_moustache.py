"""Upper-lip test: brightness and colour of the area under the nose against skin beside it, frame by frame.

s3b_moustache.py OUT CLIP_0150   Boxes are read by eye; linear light uses gamma 2.2 (assumed).
"""
import csv, subprocess, sys
from pathlib import Path
import cv2, numpy as np

out, clip = Path(sys.argv[1]), sys.argv[2]
W, H = 1920, 1080
z = np.load(out / "yuv.npz")
ix = {int(k): i for i, k in enumerate(z["idx"])}


def rgb(y, u, v):
    y, u, v = (np.float32(q) for q in (y, u, v))
    return np.stack([y + 1.402 * v, y - 0.344136 * u - 0.714136 * v, y + 1.772 * u], -1)


def f56(k):
    return rgb(z["y"][ix[k]], *[cv2.resize(np.float32(c), (320, 300)) - 128 for c in z["c"][ix[k]]]), (880, 660)


def f50(k):
    d = subprocess.run(["ffmpeg", "-v", "error", "-i", clip, "-map", "0:v:0", "-vf", f"select='eq(n,{k - 425})'", "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"], capture_output=True).stdout
    f = np.frombuffer(d, np.uint8)
    return rgb(f[: W * H].reshape(H, W), *[cv2.resize(np.float32(f[W * H + i * W * H // 4 :][: W * H // 4].reshape(H // 2, W // 2)), (W, H)) - 128 for i in (0, 1)]), (0, 0)


# (view, frame): lip box, skin box
B = {("0150", 535): ((1582, 1052, 1592, 1062), (1580, 1026, 1600, 1042)), ("0150", 537): ((1586, 1055, 1604, 1066), (1592, 1026, 1612, 1042)), ("0150", 539): ((1602, 1054, 1618, 1064), (1612, 1026, 1630, 1042)),
     ("0150", 541): ((1608, 1052, 1628, 1066), (1628, 1028, 1646, 1044)), ("0150", 542): ((1616, 1054, 1634, 1068), (1638, 1028, 1654, 1044)), ("0150", 543): ((1632, 1054, 1654, 1066), (1652, 1026, 1668, 1044)),
     ("lip free", 174): ((1034, 813, 1040, 819), (1020, 806, 1032, 814)), ("lip free", 175): ((1034, 813, 1040, 819), (1020, 806, 1032, 814)), ("lip free", 176): ((1034, 813, 1040, 819), (1020, 806, 1032, 814)), ("lip free", 177): ((1034, 813, 1040, 819), (1020, 806, 1032, 814)), ("lip free", 178): ((1032, 814, 1038, 820), (1020, 806, 1032, 814)),
     ("torch in mouth", 102): ((1040, 800, 1046, 806), (1028, 798, 1036, 808)), ("torch in mouth", 103): ((1040, 800, 1046, 806), (1026, 798, 1034, 808)), ("torch in mouth", 104): ((1040, 800, 1046, 806), (1026, 798, 1034, 808))}
rows = []
for (v, k), (a, b) in B.items():
    I, (ox, oy) = f50(k) if v == "0150" else f56(k)
    med = lambda q: np.median(((np.clip(I[q[1] - oy : q[3] - oy, q[0] - ox : q[2] - ox], 1, 255) / 255) ** 2.2).reshape(-1, 3), 0)
    r = med(a) / med(b)
    rows.append([v, k, *a, *b, *r.round(2).tolist(), round(float(r @ [0.299, 0.587, 0.114]), 2)])
    print(v, k, "lip/skin light R %.2f G %.2f B %.2f" % tuple(r))
with open(out / "MULTI_FRAME" / "upper_lip.csv", "w", newline="") as fh:
    csv.writer(fh).writerows([["view", "frame", *("lip_" + c for c in ("x0", "y0", "x1", "y1")), *("skin_" + c for c in ("x0", "y0", "x1", "y1")), "R", "G", "B", "luma"], *rows])
