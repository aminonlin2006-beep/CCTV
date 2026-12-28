"""Fuse several frames only where they agree, and only when a held-out test shows that it helps."""
from __future__ import annotations

import cv2
import numpy as np

from .metrics import gray


def align(ref, x):
    """Affine ECC onto ref. Returns (aligned, zncc) or (None, reason)."""
    a, b = gray(ref), gray(x)
    try:
        cc, W = cv2.findTransformECC(a, b, np.eye(2, 3, dtype=np.float32), cv2.MOTION_AFFINE, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5), None, 3)
    except cv2.error:
        return None, "registration did not converge"
    if np.abs(W[:, :2] - np.eye(2)).max() > 0.15:
        return None, "needs too much warping: different pose"
    return cv2.warpAffine(x, W, (ref.shape[1], ref.shape[0]), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE), float(cc)


def select(crops, ref, min_zncc):
    """crops: {index: rgb}. Splits into used / duplicate / rejected, each with a reason."""
    used, log = {ref: crops[ref]}, {ref: "reference"}
    for i in sorted(crops, key=lambda k: (abs(k - ref), k)):
        if i == ref:
            continue
        if min(float(np.abs(crops[i] - u).mean()) for u in (crops[j] for j in used)) < 0.4 / 255:
            log[i] = "duplicate of a used frame (no new information)"
            continue
        a, s = align(crops[ref], crops[i])
        if a is None:
            log[i] = f"rejected: {s}"
        elif s < min_zncc:
            log[i] = f"rejected: agreement {s:.3f} < {min_zncc} (other pose, occlusion or blur)"
        else:
            used[i], log[i] = a, f"used, agreement {s:.3f}"
    return used, log


def fuse(ref, others):
    """Mean weighted per pixel by agreement with ref: a moving hand or a changed contour contributes nothing."""
    S, W, sig = ref.copy(), np.ones(ref.shape[:2], np.float32), 6 / 255
    for o in others:
        d = cv2.GaussianBlur(np.abs(o - ref).max(2), (0, 0), 1.0)
        w = np.exp(-((d / sig) ** 2) / 2).astype(np.float32)
        S += o * w[..., None]
        W += w
    return S / W[..., None], W


def fuse_checked(crops, ref, min_zncc=0.9, max_frames=9) -> dict:
    """Held-out gate: on every other frame, does the fusion predict it better than the best single frame, without losing detail?"""
    near = dict(sorted(crops.items(), key=lambda kv: abs(kv[0] - ref))[:max_frames])
    used, log = select(near, ref, min_zncc)
    r = {"reference": ref, "frames": log, "n_used": len(used), "accepted": False, "image": None}
    if len(used) < 3:
        return r | {"reason": f"only {len(used)} mutually consistent frame(s); at least 3 are needed"}
    k, wins, gains = sorted(used), 0, []
    err = lambda a, b: float(np.mean((gray(a) - gray(b)) ** 2))
    for held in k:
        rest = [i for i in k if i != held]
        near1 = min(rest, key=lambda i: abs(i - held))
        F, _ = fuse(used[near1], [used[i] for i in rest if i != near1])
        single = min(err(used[i], used[held]) for i in rest)
        gains.append(1 - err(F, used[held]) / max(single, 1e-12))
        wins += gains[-1] > 0
    F, W = fuse(used[ref], [used[i] for i in k if i != ref])
    hf = lambda x: float(np.std(gray(x) - cv2.GaussianBlur(gray(x), (0, 0), 1.2)))
    keep = hf(F) / max(hf(used[ref]), 1e-9)
    ok = wins >= 0.7 * len(k) and np.median(gains) > 0.02 and keep > 0.8
    r |= {"held_out_wins": f"{wins}/{len(k)}", "held_out_median_gain": float(np.median(gains)), "fine_detail_kept": keep, "mean_support": float(W.mean()), "accepted": bool(ok), "image": F}
    return r | {"reason": "fusion predicts unseen frames better and keeps detail" if ok else "rejected: no clear held-out gain or detail lost; use the single frame"}
