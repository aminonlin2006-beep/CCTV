"""The empty scene as a reference: camera stability, light field on a neutral wall, change mask, shadow test."""
from __future__ import annotations

import cv2
import numpy as np

from .frames import Frame, to_rgb
from .util import PipelineError


def plate(frames) -> Frame:
    f = list(frames)
    if len(f) < 5:
        raise PipelineError("the empty scene needs at least 5 person-free frames")
    m = lambda k: np.median(np.stack([getattr(q, k) for q in f]), 0).round().astype(np.uint8)
    return Frame(-1, m("y"), m("u"), m("v"))


def camera_shift(plate_, frame) -> dict:
    """Global shift between the empty scene and a frame. If the camera moved, the empty scene must not be used."""
    a, b = (cv2.resize(q.y, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA).astype(np.float32) for q in (plate_, frame))
    (dx, dy), r = cv2.phaseCorrelate(a, b, cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F))
    return {"dx": 2 * dx, "dy": 2 * dy, "response": float(r), "usable": bool(np.hypot(dx, dy) * 2 < 2 and r > 0.2)}


class Light:
    """Smooth quadratic light field fitted on wall pixels of the empty scene; dividing by it removes the coloured cast."""

    def __init__(self, plate_, color, wall, white=1.35, gamma=0.42):
        rgb = np.clip(to_rgb(plate_, color), 1 / 255, 1) ** 2.2
        H, W = rgb.shape[:2]
        mask = np.zeros((H, W), np.uint8)
        for poly in wall:
            cv2.fillPoly(mask, [np.int32(poly)], 1)
        ys, xs = np.nonzero(mask)
        if len(ys) < 500:
            raise PipelineError("scene.wall covers fewer than 500 pixels")
        self.x0, self.y0, self.white, self.gamma = xs.mean(), ys.mean(), white, gamma
        self.span = (xs.min(), ys.min(), xs.max(), ys.max())
        A, self.q, self.resid = self._basis(xs, ys), [], []
        for c in range(3):
            t, k = np.log(rgb[ys, xs, c]), np.ones(len(ys), bool)
            for _ in range(4):  # drop joints, tools and stains
                q = np.linalg.lstsq(A[k], t[k], rcond=None)[0]
                r = np.abs(t - A @ q)
                k = r < 2.5 * max(np.median(r[k]), 1e-3)
            self.q.append(q)
            self.resid.append(float(np.std((t - A @ q)[k])))

    def _basis(self, x, y):
        x0, y0, x1, y1 = self.span  # no extrapolation of the quadratic outside the wall
        x, y = (np.clip(x, x0, x1) - self.x0) / 300, (np.clip(y, y0, y1) - self.y0) / 300
        return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1)

    def apply(self, rgb, x, y, scale=1):
        """rgb was rendered with its left/top edge at luma (x, y) and `scale` output px per luma px."""
        h, w = rgb.shape[:2]
        gx, gy = np.meshgrid(x + (np.arange(w) + 0.5) / scale - 0.5, y + (np.arange(h) + 0.5) / scale - 0.5)
        L = np.exp(self._basis(gx, gy) @ np.stack(self.q, -1))
        return (np.clip(np.clip(rgb, 1 / 255, 1) ** 2.2 / L / self.white, 0, 1) ** self.gamma).astype(np.float32)


def change_mask(plate_, frame, k=5.0) -> np.ndarray:
    """What differs from the empty scene (person + shadow). White on white is missed: a hint, not an outline."""
    up = lambda p: cv2.resize(p.astype(np.float32), frame.y.shape[::-1], interpolation=cv2.INTER_LINEAR)
    d = ((frame.y.astype(np.float32) - plate_.y) / 6) ** 2 + 2 * ((up(frame.u) - up(plate_.u)) / 2.5) ** 2 + 2 * ((up(frame.v) - up(plate_.v)) / 2.5) ** 2
    m = (cv2.GaussianBlur(np.sqrt(d), (0, 0), 0.8) > k).astype(np.uint8)
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def texture_kept(plate_, frame, sigma=4):
    """Local correlation with the empty scene: high = background seen (perhaps in shadow), low = covered by a body."""
    a, b = np.log(frame.y.astype(np.float32) + 4), np.log(plate_.y.astype(np.float32) + 4)
    g = lambda x: cv2.GaussianBlur(x, (0, 0), sigma)
    return (g(a * b) - g(a) * g(b)) / np.sqrt(np.maximum(g(a * a) - g(a) ** 2, 1e-6) * np.maximum(g(b * b) - g(b) ** 2, 1e-6))
