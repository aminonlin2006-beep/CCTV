"""Follow one head from a seed box: template search, then sub-pixel ECC. Low scores are reported, not hidden."""
from __future__ import annotations

import cv2
import numpy as np


def follow(frames, seed_pos, box, min_score=0.6):
    """frames: consecutive list; box: (x,y,w,h) in frames[seed_pos]. Returns {frame index: (cx, cy, score)}; stops when the head is lost."""
    lum = [f.y.astype(np.float32) for f in frames]
    x, y, w, h = box
    size = (int(round(w)), int(round(h)))
    q = max(6, int(0.25 * max(size)))
    out = {seed_pos: (x + w / 2, y + h / 2, 1.0)}

    def step(i, j):
        c = np.array(out[i][:2])
        T = cv2.getRectSubPix(lum[i], size, tuple(c))
        A = cv2.getRectSubPix(lum[j], (size[0] + 2 * q, size[1] + 2 * q), tuple(c))
        _, v, _, p = cv2.minMaxLoc(cv2.matchTemplate(A, T, cv2.TM_CCOEFF_NORMED))
        g = c + np.array(p) - q
        try:
            _, W = cv2.findTransformECC(T, cv2.getRectSubPix(lum[j], size, tuple(g)), np.eye(2, 3, dtype=np.float32), cv2.MOTION_TRANSLATION,
                                        (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-4))
            if np.abs(W[:, 2]).max() < 2:
                g = g + W[:, 2]
        except cv2.error:
            pass  # ECC did not converge: the integer template position stands
        if v < min_score:
            return False
        out[j] = (float(g[0]), float(g[1]), float(v))
        return True

    for rng in (range(seed_pos + 1, len(frames)), range(seed_pos - 1, -1, -1)):
        prev = seed_pos
        for j in rng:
            if not step(prev, j):
                break
            prev = j
    return {frames[k].index: v for k, v in sorted(out.items())}
