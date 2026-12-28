"""Change and agreement measures. Without a true reference none of them shows that a detail is real."""
from __future__ import annotations

import cv2
import numpy as np


def gray(x):
    return x.astype(np.float32) @ np.float32([0.299, 0.587, 0.114])


def psnr(a, b):
    e = float(np.mean((a.astype(np.float64) - b) ** 2))
    return 99.0 if e < 1e-10 else float(-10 * np.log10(e))


def ssim(a, b):
    a, b = (gray(q) if q.ndim == 3 else q.astype(np.float32) for q in (a, b))
    g = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)
    ma, mb = g(a), g(b)
    va, vb, c = g(a * a) - ma * ma, g(b * b) - mb * mb, g(a * b) - ma * mb
    return float((((2 * ma * mb + 1e-4) * (2 * c + 9e-4)) / ((ma * ma + mb * mb + 1e-4) * (va + vb + 9e-4))).mean())


_lp = {}


def lpips(a, b):
    """None when the optional package or its backbone weights are not installed."""
    try:
        import torch
        if "n" not in _lp:
            import lpips as L
            _lp["n"] = L.LPIPS(net="alex", verbose=False).eval()
        t = lambda x: torch.from_numpy(x.astype(np.float32).transpose(2, 0, 1)[None] * 2 - 1)
        with torch.no_grad():
            return float(_lp["n"](t(a), t(b)))
    except Exception as e:  # optional metric: keep the reason in the report instead of a number
        _lp["error"] = f"{type(e).__name__}: {str(e)[:120]}"
        return None


def geometry_shift(ref, out, scale):
    """Optical flow between the plain upscale and the output, in NATIVE pixels: how far a model moved contours."""
    n = lambda x: (np.clip((gray(x) - gray(x).min()) / max(np.ptp(gray(x)), 1e-3), 0, 1) * 255).astype(np.uint8)
    a, b = n(ref), n(out)
    d = np.linalg.norm(cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(a, b, None), axis=2) / scale
    g = np.hypot(cv2.Sobel(cv2.GaussianBlur(a, (0, 0), 2), cv2.CV_32F, 1, 0), cv2.Sobel(cv2.GaussianBlur(a, (0, 0), 2), cv2.CV_32F, 0, 1))
    d = d[g >= np.percentile(g, 70)]  # flow is meaningless on flat areas
    return {"median_px": float(np.median(d)), "p95_px": float(np.percentile(d, 95))}


def change(native, out, scale, with_lpips=False, zoom=1.0) -> dict:
    """native: model input; out: output at `scale`x. zoom: how much the input had already been enlarged (aligned face crops), so that
    every figure refers to recorded pixels."""
    h, w = native.shape[:2]
    small = (max(8, round(w / zoom)), max(8, round(h / zoom)))
    back, seen = (cv2.resize(q, small, interpolation=cv2.INTER_AREA) for q in (out, native))
    up = np.clip(cv2.resize(native, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC), 0, 1)
    hf = lambda x: float(np.std(gray(x) - cv2.GaussianBlur(gray(x), (0, 0), 0.6 * scale * zoom)))
    return {"consistency_psnr": psnr(back, seen), "consistency_ssim": ssim(back, seen), "lpips_to_plain_upscale": lpips(up, out) if with_lpips else None,
            "geometry_shift": geometry_shift(up, out, scale * zoom), "fine_detail_ratio": hf(out) / max(hf(up), 1e-6),
            "meaning": "difference from the input image only; not accuracy, not identity"}
