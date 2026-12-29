"""Wide colour-corrected clip: detail from luminance only, colour from smoothed channels.

Usage: luma_colour_clip.py SEGMENT EMPTY_START FIRST COUNT OUT.mp4
Frame numbers are decode indices. PROCESSING-RECOVERED: no model, no sharpening,
no mixing between frames. The source is only read. The wall polygon belongs to
the static CAM3 up-view (01:55-01:57:19).
"""
import subprocess
import sys

import cv2
import numpy as np

W, H = 1920, 1080
WALL = [[560, 625], [1000, 715], [1200, 765], [1130, 840], [985, 850], [950, 960], [560, 940]]


def read(path, a, n):
    out = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-map", "0:v:0", "-vf",
         f"select='between(n,{a},{a + n - 1})'", "-fps_mode", "passthrough",
         "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"], capture_output=True, check=True).stdout
    x = np.frombuffer(out, np.uint8).reshape(-1, H * 3 // 2, W)
    if len(x) != n:
        raise SystemExit(f"expected {n} frames from {a}, got {len(x)}")
    return x[:, :H].astype("f"), x[:, H:].reshape(n, 2, H // 2, W // 2).astype("f")


def rgb(y, c):
    u, v = (cv2.resize(p, (W, H), interpolation=cv2.INTER_LINEAR) - 128 for p in c)
    return np.stack([y + 1.402 * v, y - .344136 * u - .714136 * v, y + 1.772 * u], -1)


def blur(a, s=3.):
    return cv2.GaussianBlur(a.astype("f"), (0, 0), s)


def wall_light(p):
    """Robust quadratic fit on bare wall, held constant outside the wall."""
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.array(WALL)], 1)
    cv2.circle(m, (900, 752), 50, 0, -1)
    cv2.line(m, (930, 760), (1140, 865), 0, 30)
    ys, xs = np.nonzero(m)

    def basis(x, y):
        x, y = (x - 900) / 400., (y - 780) / 400.
        return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1)
    A, v, w = basis(xs, ys), p[ys, xs], np.ones(len(ys))
    for _ in range(8):
        k = np.linalg.lstsq(A * w[:, None], v * w, rcond=None)[0]
        w = np.maximum(1, np.abs(v - A @ k) / 4) ** -.5
    gx, gy = np.meshgrid(np.clip(np.arange(W), 520, 1200), np.clip(np.arange(H), 640, 960))
    return blur(basis(gx, gy) @ k, 25)


def shoulder(x):
    return np.where(x < 170, x, 170 + 85 * (1 - np.exp(-np.maximum(x - 170, 0) / 170)))


def main(path, empty, first, count, out):
    y, c = read(path, empty, 25)
    y0, c0 = np.median(y, 0), np.median(c, 0)
    ly = np.maximum(wall_light(y0), 35)
    lc = np.stack([np.maximum(wall_light(p), lo)
                   for p, lo in zip(np.moveaxis(rgb(y0, c0), -1, 0), (15, 35, 60))], -1)
    enc = subprocess.Popen(
        ["ffmpeg", "-n", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
         "-r", "25", "-i", "-", "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", out],
        stdin=subprocess.PIPE)
    for a in range(first, first + count, 25):
        y, c = read(path, a, min(25, first + count - a))
        for yi, ci in zip(y, c):
            r, d = np.clip(rgb(yi, ci), 1, 255) / lc, yi / ly
            o = blur(r) / np.maximum(blur(d), .05)[..., None] * d[..., None] * 130
            enc.stdin.write(np.clip(shoulder(o), 0, 255).astype(np.uint8).tobytes())
    enc.stdin.close()
    if enc.wait():
        raise SystemExit("encoder failed")


if __name__ == "__main__":
    s, e, f, n, o = sys.argv[1:]
    main(s, int(e), int(f), int(n), o)
