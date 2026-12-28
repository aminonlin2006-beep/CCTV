"""Per-frame face quality and a ranking that sharpness alone cannot win."""
from __future__ import annotations

import csv

import cv2
import numpy as np

from .util import PipelineError

POSES = ("frontal", "three_quarter", "profile", "unknown")


def pose_from_landmarks(lm):
    """Coarse yaw class from five detector points. A rough proxy; pitch and roll are not measured."""
    if lm is None:
        return "unknown", None
    le, re, nose = lm[0], lm[1], lm[2]
    eye = re - le
    d = np.linalg.norm(eye)
    vert = np.linalg.norm((lm[3] + lm[4]) / 2 - (le + re) / 2)
    if vert < 1e-3:
        return "unknown", None
    if d / vert < 0.35:
        return "profile", None
    off = abs(float(np.dot(nose - (le + re) / 2, eye / d)) / d)
    return ("frontal" if off < 0.18 else "three_quarter" if off < 0.45 else "profile"), off


def perceptual_blur(y):
    """Crete et al. style no-reference blur, 0 (sharp) .. 1 (blurred)."""
    y = y.astype(np.float32)
    r = []
    for ax, k in ((1, (9, 1)), (0, (1, 9))):
        d, db = np.abs(np.diff(y, axis=ax)), np.abs(np.diff(cv2.blur(y, k), axis=ax))
        r.append(1 - np.maximum(0, d - db).sum() / max(d.sum(), 1e-6))
    return float(max(r))


def measure(frame, box, track=None, landmarks=None, score=None, parts=None, prev=None):
    x, y, w, h = box
    H, W = frame.y.shape
    x0, y0, x1, y1 = max(0, int(x)), max(0, int(y)), min(W, int(np.ceil(x + w))), min(H, int(np.ceil(y + h)))
    p = frame.y[y0:y1, x0:x1].astype(np.float32)
    if p.size < 64:
        raise PipelineError(f"face box is outside frame {frame.index}")
    lo, hi = np.percentile(p, [5, 95])
    s = cv2.GaussianBlur(p, (0, 0), 0.7)
    gx, gy = cv2.Sobel(s, cv2.CV_32F, 1, 0), cv2.Sobel(s, cv2.CV_32F, 0, 1)
    J = np.array([[np.mean(gx * gx), np.mean(gx * gy)], [np.mean(gx * gy), np.mean(gy * gy)]])
    ev = np.linalg.eigvalsh(J)
    pose, off = pose_from_landmarks(landmarks)
    return {
        "index": frame.index, "x": x, "y": y, "w": w, "h": h, "face_px": float(min(w, h)), "confidence": score,
        "track_score": track, "sharpness": float(cv2.Laplacian(s, cv2.CV_32F).var() / max(p.var(), 1)), "blur": perceptual_blur(p),
        # anisotropy hints at directional blur; displacement is motion BETWEEN frames, not blur during exposure
        "gradient_anisotropy": float((ev[1] - ev[0]) / max(ev.sum(), 1e-6)),
        "displacement_px": float(np.hypot(x + w / 2 - prev[0], y + h / 2 - prev[1])) if prev is not None else None,
        "mean_luma": float(p.mean()), "dark_share": float((p < 20).mean()), "bright_share": float((p > 245).mean()), "contrast": float(hi - lo),
        "pose": pose, "yaw_proxy": off, "visible_parts": parts, "occluded": None, "pose_source": "landmarks" if landmarks is not None else None, "note": "",
    }


def annotate(rows, path):
    """Human observations win over automatic guesses. CSV columns: index, occluded (0..1), pose, note."""
    with open(path, newline="", encoding="utf-8") as fh:
        a = {int(r["index"]): r for r in csv.DictReader(fh)}
    for r in rows:
        if q := a.get(r["index"]):
            if q.get("occluded"):
                r["occluded"] = float(q["occluded"])
            if q.get("pose"):
                if q["pose"] not in POSES:
                    raise PipelineError(f"annotation pose must be one of {POSES}")
                r["pose"], r["pose_source"] = q["pose"], "human"
            r["note"] = q.get("note") or ""


def _visibility(r):
    if r["occluded"] is not None:
        return 1 - r["occluded"]
    if r["visible_parts"]:
        need = ("eye", "nose", "mouth")
        return sum(r["visible_parts"][k] > 0.002 for k in need) / len(need)
    return 0.5  # unknown is neutral, and flagged in `unknown`


def rank(rows, cfg):
    """Weighted geometric mean of bounded terms: one bad property cannot be bought back with extreme sharpness."""
    if not rows:
        return []
    smax = max(np.percentile([r["sharpness"] for r in rows], 90), 1e-6)
    W = cfg["weights"]
    for r in rows:
        t = {
            "visibility": _visibility(r), "size": min(1, r["face_px"] / 100), "sharpness": min(1, r["sharpness"] / smax),
            "exposure": max(0.0, 1 - 2 * (r["dark_share"] + r["bright_share"])) * min(1, r["mean_luma"] / 60),
            "contrast": min(1, r["contrast"] / 80), "motion": 1 / (1 + (r["displacement_px"] or 0) / max(1, 0.1 * r["face_px"])),
            "confidence": 0.5 if r["confidence"] is None else r["confidence"],  # 0 = the detector looked and saw no face
            "pose": 1.0 if not cfg["prefer_pose"] else (0.5 if r["pose"] == "unknown" else 1.0 if r["pose"] == cfg["prefer_pose"] else 0.3),
        }
        r["terms"] = {k: round(float(v), 3) for k, v in t.items()}
        r["unknown"] = [k for k, u in (("visibility", r["occluded"] is None and not r["visible_parts"]), ("pose", r["pose"] == "unknown"), ("confidence", r["confidence"] is None)) if u]
        r["too_small"] = r["face_px"] < cfg["min_face_px"]
        r["score"] = float(np.exp(sum(W[k] * np.log(max(t[k], 0.02)) for k in t) / sum(W[k] for k in t))) * (0.25 if r["too_small"] else 1)
    return sorted(rows, key=lambda r: -r["score"])
