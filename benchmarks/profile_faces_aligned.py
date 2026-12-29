"""Re-test of the generative face models WITH landmark alignment, on the same 35 profile subjects and degradation as exp6 (that run fed them unaligned crops).
Needs the exp6 working folder (public Open Images photos, not stored in the repository). python benchmarks/profile_faces_aligned.py A|B OUT.json, run inside that folder."""
import json
import sys

import cv2
import numpy as np

sys.path[:0] = ["/home/user/CCTV", "."]
import prep
from cctv_pipeline import config
from cctv_pipeline.models import Restorer, face_input

cond, out = sys.argv[1:3]
c, sig = prep.COND[cond], json.load(open("cal.json"))[cond]
S, n, L = c["S"], c["n"], c["L"]
B, off = n * S, (c["c"] - n) * S // 2
rt = config.DEFAULTS["runtime"] | {"device": "cpu", "threads": 2, "batch": 1}
MODELS = [Restorer(m, rt) for m in ("GFPGANv1.4", "CodeFormer")] if len(sys.argv) < 4 else [Restorer(sys.argv[3], rt)]
band = lambda y: prep.G(y, 0.45 * S) - prep.G(y, 1.6 * S)


def regions(lm):  # identical to exp6
    r = {}
    for k, p, a in (("eye", lm[:2].mean(0), 0.13), ("nose", lm[2] - [0.05 * L * S, 0], 0.12), ("mouth", lm[3:].mean(0), 0.12)):
        h = a * L * S
        x, y = np.clip(p - off, h, B - h - 1)
        r[k] = np.s_[int(y - h):int(y + h), int(x - h):int(x + h)]
    m = B / 2
    r["face"] = np.s_[int(m - 0.42 * L * S):int(m + 0.45 * L * S), int(m - 0.32 * L * S):int(m + 0.36 * L * S)]
    return r


res = {}
for i, s in enumerate(prep.SUB):
    g, lm = prep.gt(s, c)
    truth, reg = g[off:off + B, off:off + B], regions(lm)
    x = prep.degrade(g, c, sig, 1000 + i)[0][4]
    base = np.clip(cv2.resize(x, (B, B), interpolation=cv2.INTER_CUBIC), 0, 1)
    pts = (lm - off + 0.5) / S - 0.5
    img, how, _ = face_input(x, pts)
    M, _ = cv2.estimateAffinePartial2D(np.float32((pts + 0.5) * S - 0.5), __import__("cctv_pipeline.models", fromlist=["FFHQ"]).FFHQ, method=cv2.LMEDS)
    cand = {"bicubic": base}
    for R in MODELS:
        if not R.face:  # denoiser or super-resolution: plain native crop, as in exp6
            cand[R.name] = np.clip(cv2.resize(R([x])[0], (B, B), interpolation=cv2.INTER_CUBIC if R.scale < S else cv2.INTER_AREA), 0, 1)
            continue
        o = cv2.warpAffine(R([img])[0], M, (B, B), flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=(-1, -1, -1))
        cand[R.name] = np.where(o < 0, base, o)
    Yt, d = prep.Y(truth), {}
    for k, v in cand.items():
        y, d[k] = prep.Y(v.astype(np.float32)), {}
        for a, sl in reg.items():
            p, q = band(y)[sl], band(Yt)[sl]
            z, e = float(np.corrcoef(p.ravel(), q.ravel())[0, 1]), float(p.std() / q.std())
            d[k][a] = dict(hf=z, psnr=float(-10 * np.log10(((y[sl] - Yt[sl]) ** 2).mean())), energy=e, false=float(e * np.sqrt(max(0, 1 - z * z))))
    res[i] = d
    json.dump(res, open(out, "w"))
print(cond, how, len(res))
