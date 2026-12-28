"""Compression-artefact indicators measured on the actual frames. They compare recordings; they are not a verdict on a face."""
from __future__ import annotations

import cv2
import numpy as np


def blockiness(y, n=8):
    """Mean step across the n-px coding grid divided by the step elsewhere (about 1 = no visible grid)."""
    y = y.astype(np.float32)
    r = []
    for d in (np.abs(np.diff(y, axis=1)), np.abs(np.diff(y, axis=0)).T):
        p = np.arange(d.shape[1]) % n
        r.append(d[:, p == n - 1].mean() / max(d[:, p != n - 1].mean(), 1e-6))
    return float(np.mean(r))


def ringing(y):
    """Local activity 3-6 px beside strong edges relative to flat areas (above 1 = halo / mosquito noise)."""
    y = y.astype(np.float32)
    g = np.hypot(cv2.Sobel(y, cv2.CV_32F, 1, 0), cv2.Sobel(y, cv2.CV_32F, 0, 1))
    e = (g > max(np.percentile(g, 98), 80)).astype(np.uint8)
    if e.sum() < 50:
        return None
    k = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    near = (cv2.dilate(e, k(6)) > 0) & (cv2.dilate(e, k(3)) == 0)
    far = cv2.dilate(e, k(16)) == 0
    a = np.abs(y - cv2.GaussianBlur(y, (0, 0), 1.2))
    return float(a[near].mean() / max(a[far].mean(), 1e-3)) if near.sum() > 50 and far.sum() > 50 else None


def detail(y):
    return float(np.abs(cv2.Laplacian(y.astype(np.float32), cv2.CV_32F)).mean())


def analyse(frames, rows, info) -> dict:
    b, r, det, by_type, prev, resid = [], [], [], {}, None, []
    for f in frames:
        b.append(blockiness(f.y))
        q = ringing(f.y)
        r += [q] if q is not None else []
        d = detail(f.y)
        det.append(d)
        by_type.setdefault(rows[f.index]["type"], []).append(d)
        if prev is not None and prev.index == f.index - 1:
            resid.append((rows[f.index]["type"], float(np.median(np.abs(f.y.astype(np.int16) - prev.y)))))
        prev = f
    t = {k: float(np.mean(v)) for k, v in by_type.items()}
    px = info["width"] * info["height"]
    fps = info["measured_fps"] or 25
    return {
        "frames_measured": len(b), "blockiness_8px": float(np.mean(b)), "ringing_ratio": float(np.mean(r)) if r else None,
        "fine_detail_mean": float(np.mean(det)), "fine_detail_by_frame_type": t,
        "gop_pulsing": (t["I"] / t["P"] - 1) if "I" in t and "P" in t else None,
        "temporal_median_change": float(np.mean([x for _, x in resid])) if resid else None,
        "bits_per_pixel": info["video_kbps_measured"] * 1000 / fps / px if info["video_kbps_measured"] else None,
        "slice_qp_median": (info["slice_qp"] or {}).get("median"),
        "reading": {"blockiness_8px": "about 1.0 = no visible 8-px grid", "ringing_ratio": "above 1 = extra activity next to strong edges",
                    "gop_pulsing": "relative detail change between I and P frames; 0 = none"},
    }
