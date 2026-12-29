"""Fuse the frames where the head is almost still, and undo the camera's own over-sharpening.

Usage: still_window_fusion.py SEGMENT OUT_DIR
Camera response (docs/CAMERA_FA.md) is (1+g)*G(s1) - g*G(hypot(s1, s2)), fitted on
static mortar joints and one steel post. PROCESSING-RECOVERED: affine alignment, mean,
linear inverse filter; no model. Prints a held-out check for every window.
"""
import pathlib
import subprocess
import sys

import cv2
import numpy as np

S1, GAIN, S2 = 0.72, 5.0, 1.18
CROP = (940, 700, 260, 240)
# reference decode index, search range, box in crop pixels, head polygon in box pixels
WINDOWS = {
    "A_profile": (946, (941, 951), (50, 55, 130, 130),
                  [(8, 20), (40, 12), (66, 28), (66, 45), (60, 62), (35, 72), (12, 48), (3, 40)]),
    "B_still": (1031, (1016, 1043), (45, 60, 120, 135),
                [(12, 28), (25, 5), (55, 8), (63, 28), (62, 52), (50, 58), (38, 70), (20, 55)]),
}
PAD, MIN_CC = 16, .975


def blur(a, s):
    return cv2.GaussianBlur(a, (0, 0), s)


def read(path, a, b):
    x, y, w, h = CROP
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-map", "0:v:0", "-vf",
                          f"select='between(n,{a},{b})',crop={w}:{h}:{x}:{y}", "-fps_mode", "passthrough",
                          "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
    v = np.frombuffer(out, np.uint8).reshape(-1, h, w).astype("f")
    if len(v) != b - a + 1:
        raise SystemExit(f"expected {b - a + 1} frames, got {len(v)}")
    return v


def undo_sharpening(a, keep=.6, eps=.05):
    """keep: how much mild edge boost is left for legibility (0 = plain 0.6 px Gaussian)."""
    p = np.pad(a, 24, mode="reflect")
    fy, fx = np.meshgrid(*[np.fft.fftfreq(n) * 2 * np.pi for n in p.shape], indexing="ij")
    w = fx ** 2 + fy ** 2
    h = (1 + GAIN) * np.exp(-w * S1 ** 2 / 2) - GAIN * np.exp(-w * (S1 ** 2 + S2 ** 2) / 2)
    t = np.exp(-w * .6 ** 2 / 2) * (1 + 2 * keep * (1 - np.exp(-w * 1.6 ** 2 / 2)))
    return np.real(np.fft.ifft2(np.fft.fft2(p) * t * h / (h * h + eps)))[24:-24, 24:-24]


def fuse(path, ref, span, box, poly):
    a, b = span[0], span[1] - 1
    v = read(path, a, b)
    x0, y0, x1, y1 = box
    cut = lambda k: v[k - a][y0 - PAD:y1 + PAD, x0 - PAD:x1 + PAD]
    t = blur(v[ref - a][y0:y1, x0:x1], .8)
    h, w = t.shape
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [np.array(poly)], 255)
    T = {ref: (1., np.array([[1, 0, PAD], [0, 1, PAD]], "f"))}
    for step in (1, -1):
        k, m = ref + step, T[ref][1]
        while a <= k <= b:
            mi = cv2.warpAffine(mask, m, (w + 2 * PAD, h + 2 * PAD), flags=cv2.INTER_NEAREST)
            try:
                c, m = cv2.findTransformECC(t, blur(cut(k), .8), m.copy(), cv2.MOTION_AFFINE, (3, 100, 1e-6), mi, 3)
            except cv2.error:
                break
            T[k] = (c, m)
            k += step
    keep = sorted(k for k in T if T[k][0] > MIN_CC)
    A = {k: cv2.warpAffine(cut(k), T[k][1], (w, h), flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP) for k in keep}
    M = cv2.erode(mask, np.ones((3, 3))) > 0
    rms = lambda p, q: float(np.sqrt(np.mean((blur(p, .6) - blur(q, .6))[M] ** 2)))
    rows = []
    for k in keep:  # frames >=3 apart only: neighbours are predicted from each other by the codec
        far = [j for j in keep if abs(j - k) >= 3]
        if len(far) > 2:
            rows.append((rms(np.mean([A[j] for j in far], 0), A[k]), np.mean([rms(A[j], A[k]) for j in far])))
    q = np.array(rows).reshape(-1, 2)
    return A[ref], np.mean([A[k] for k in keep], 0), keep, q


if __name__ == "__main__":
    src, out = sys.argv[1], pathlib.Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    for name, win in WINDOWS.items():
        one, mean, used, q = fuse(src, *win)
        print(name, "frames", used, f"held-out rms fused {q[:, 0].mean():.2f} single {q[:, 1].mean():.2f}"
              f" wins {(q[:, 0] < q[:, 1]).sum()}/{len(q)}" if len(q) else "held-out check: too few frames")
        for tag, im in (("single", one), ("fused", mean), ("fused_unsharpened", undo_sharpening(mean))):
            cv2.imwrite(str(out / f"{name}_{tag}.png"), np.clip(im, 0, 255).round().astype(np.uint8))
