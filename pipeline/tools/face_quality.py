#!/usr/bin/env python3
"""Rank frames by observable face quality. No identity inference.

Components (each 0..1, higher = better), all measured on the face ROI:
  sharpness   Laplacian variance + Tenengrad, log-normalised
  blur        inverse of edge-spread estimate (gradient falloff)
  face_size   face width in pixels (more pixels = more real detail)
  exposure    fraction of ROI pixels not clipped to black/white
  angle       proxy from eye positions when both eyes are detected;
              UNKNOWN (excluded, not zeroed) when they are not
  occlusion   proxy from visible-feature coverage (eyes found, edge
              balance between upper/lower face); labelled a proxy with
              low confidence, never a certainty

Face ROI comes from, in order: --roi (manual, same for all frames),
YuNet (--yunet-model, OpenCV FaceDetectorYN; detections are size-filtered
so giant false positives on walls/sky are rejected), a Haar cascade, or
--whole-frame (labelled not-a-face). Manual evidence
flags (mustache_visible, hand_direction, ...) can be supplied per file
via --flags CSV and are carried through untouched for the hard gate.
Unknown components are excluded and weights renormalised; the output
says which components were unknown for every frame.
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

WEIGHTS = {"sharpness": 0.30, "blur": 0.15, "face_size": 0.20,
           "exposure": 0.10, "angle": 0.15, "occlusion": 0.10}


def weighted_score(components: dict, weights=WEIGHTS):
    """Renormalise over known components only. Returns (score, unknown)."""
    known = {k: v for k, v in components.items() if v is not None}
    unknown = [k for k in weights if components.get(k) is None]
    if not known:
        return None, unknown
    total_w = sum(weights[k] for k in known)
    score = sum(weights[k] * known[k] for k in known) / total_w
    return round(score * 100, 2), unknown


def _norm_log(value, lo, hi):
    if value <= 0:
        return 0.0
    return max(0.0, min(1.0, (math.log10(value) - lo) / (hi - lo)))


def pick_yunet_face(detections):
    """Best plausible face from YuNet rows [x,y,w,h,landmarks...,score].

    On the real nahalestan frames the face is ~35-55 px wide; at a 0.3
    threshold YuNet also fires on 170-490 px wall/sky regions. Reject
    boxes outside 20-200 px width or with implausible aspect, then take
    the highest detector score. Returns the row or None.
    """
    good = []
    for r in detections or []:
        x, y, w, h = (float(v) for v in r[:4])
        if 20 <= w <= 200 and 0.8 <= h / w <= 2.0 and x >= 0 and y >= 0:
            good.append(r)
    return max(good, key=lambda r: float(r[-1])) if good else None


def rank_key(r):
    """Face-ROI frames always outrank whole-frame NOT_A_FACE frames.

    A sharp background scores ~96 whole-frame while the real ~40px face
    scores ~72; sorting by score alone selects background, not face.
    """
    is_face = r.get("roi_source") != "whole_frame_NOT_A_FACE"
    return (is_face, r.get("score_0_100") or 0)


def assess_image(path: Path, roi=None, whole_frame=False, yunet_model=None):
    try:
        import cv2
        import numpy as np
    except ImportError as e:  # pragma: no cover
        raise SystemExit(
            "opencv-python-headless and numpy are required "
            f"(pip install opencv-python-headless numpy): {e}")
    img = cv2.imread(str(path))
    if img is None:
        return {"file": path.name, "error": "unreadable image"}
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    roi_source = "manual"
    detector_score = None
    if roi is None and not whole_frame and yunet_model:
        det = cv2.FaceDetectorYN.create(
            str(yunet_model), "", (w, h), 0.3, 0.3, 5000)
        _, faces = det.detect(img)
        best = pick_yunet_face(
            [] if faces is None else [list(map(float, f)) for f in faces])
        if best is not None:
            roi = tuple(int(round(v)) for v in best[:4])
            roi_source = "yunet"
            detector_score = round(float(best[-1]), 3)
    if roi is None and not whole_frame and hasattr(cv2, "CascadeClassifier"):
        cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        faces = cascade.detectMultiScale(gray, 1.1, 5, minSize=(24, 24))
        if len(faces):
            x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])
            roi = (int(x), int(y), int(fw), int(fh))
            roi_source = "haar_frontalface"
    if roi is None:
        roi = (0, 0, w, h)
        roi_source = "whole_frame_NOT_A_FACE"
    x, y, fw, fh = roi
    x, y = max(0, x), max(0, y)
    fw, fh = min(fw, w - x), min(fh, h - y)
    face = gray[y:y + fh, x:x + fw]
    if face.size == 0:
        return {"file": path.name, "error": "empty ROI"}

    lap_var = float(cv2.Laplacian(face, cv2.CV_64F).var())
    gx = cv2.Sobel(face, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(face, cv2.CV_64F, 0, 1, ksize=3)
    tenengrad = float(np.mean(gx ** 2 + gy ** 2))
    sharpness = 0.6 * _norm_log(lap_var, 0.5, 3.0) \
        + 0.4 * _norm_log(tenengrad, 1.0, 4.0)
    # Blur proxy: strong gradients concentrated in few pixels = sharper.
    grad_mag = np.sqrt(gx ** 2 + gy ** 2)
    blur = float(min(1.0, np.percentile(grad_mag, 99) / 120.0))
    face_size = float(min(1.0, fw / 160.0))  # 160px-wide face = full marks
    clipped = float(np.mean((face <= 5) | (face >= 250)))
    exposure = 1.0 - min(1.0, clipped * 2)

    # Eye-based angle / occlusion proxies.
    angle = None
    eyes_found = 0
    upper = face[: fh // 2, :]
    eyes = []
    if hasattr(cv2, "CascadeClassifier"):
        eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_eye.xml")
        eyes = eye_cascade.detectMultiScale(
            upper, 1.1, 5, minSize=(max(6, fw // 12),) * 2)
    eyes = sorted([tuple(map(int, e)) for e in eyes],
                  key=lambda e: e[0])[:2]
    eyes_found = len(eyes)
    if eyes_found == 2:
        (x1, y1, w1, h1), (x2, y2, w2, h2) = eyes
        c1 = (x1 + w1 / 2, y1 + h1 / 2)
        c2 = (x2 + w2 / 2, y2 + h2 / 2)
        roll = abs(math.degrees(math.atan2(c2[1] - c1[1], c2[0] - c1[0])))
        inter_eye_ratio = abs(c2[0] - c1[0]) / fw if fw else 0
        # Frontal: roll ~0 and inter-eye ~0.4-0.5 of face width.
        angle = max(0.0, 1.0 - roll / 45.0) * \
            max(0.0, 1.0 - abs(inter_eye_ratio - 0.45) / 0.45)
    # Occlusion proxy: eye visibility + upper/lower edge balance.
    edges = cv2.Canny(face, 50, 150)
    upper_edge = float(np.mean(edges[: fh // 2] > 0)) if fh > 1 else 0.0
    lower_edge = float(np.mean(edges[fh // 2:] > 0)) if fh > 1 else 0.0
    balance = 1.0 - abs(upper_edge - lower_edge) / \
        max(upper_edge + lower_edge, 1e-9)
    # Without an eye detector (OpenCV >= 5 dropped Haar), occlusion rests
    # on edge balance alone and angle stays UNKNOWN, never invented.
    occlusion = 0.6 * (eyes_found / 2.0) + 0.4 * balance \
        if hasattr(cv2, "CascadeClassifier") else balance

    components = {
        "sharpness": round(sharpness, 4),
        "blur": round(blur, 4),
        "face_size": round(face_size, 4),
        "exposure": round(exposure, 4),
        "angle": round(angle, 4) if angle is not None else None,
        "occlusion": round(occlusion, 4),
    }
    score, unknown = weighted_score(components)
    return {
        "file": path.name,
        "path": str(path),
        "roi": [x, y, fw, fh],
        "roi_source": roi_source,
        "detector_score": detector_score,
        "face_width_px": fw,
        "face_height_px": fh,
        "laplacian_variance": round(lap_var, 2),
        "tenengrad": round(tenengrad, 2),
        "eyes_found": eyes_found,
        "components": components,
        "unknown_components": unknown,
        "occlusion_is_proxy": True,
        "angle_is_proxy": True,
        "score_0_100": score,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("images", nargs="+", type=Path)
    ap.add_argument("--roi", help="manual face ROI x,y,w,h for all frames")
    ap.add_argument("--whole-frame", action="store_true")
    ap.add_argument("--yunet-model", type=Path,
                    help="YuNet ONNX (face_detection_yunet_2023mar.onnx)")
    ap.add_argument("--flags", type=Path,
                    help="CSV with file,mustache_visible,hand_direction,...")
    ap.add_argument("--out-json", type=Path)
    ap.add_argument("--out-csv", type=Path)
    args = ap.parse_args(argv)
    roi = tuple(int(v) for v in args.roi.split(",")) if args.roi else None
    flags = {}
    if args.flags and args.flags.exists():
        with args.flags.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                flags[row["file"]] = {k: v for k, v in row.items()
                                      if k != "file"}
    results = []
    for p in args.images:
        r = assess_image(p, roi=roi, whole_frame=args.whole_frame,
                         yunet_model=args.yunet_model)
        if p.name in flags:
            r["evidence_flags"] = flags[p.name]
        results.append(r)
    results.sort(key=rank_key, reverse=True)
    for i, r in enumerate(results, 1):
        r["rank"] = i
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, ensure_ascii=False,
                                            indent=2), encoding="utf-8")
    if args.out_csv:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        fields = ["rank", "file", "score_0_100", "face_width_px",
                  "laplacian_variance", "eyes_found", "roi_source",
                  "unknown_components"]
        with args.out_csv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            for r in results:
                row = dict(r)
                row["unknown_components"] = ";".join(
                    r.get("unknown_components", []))
                w.writerow(row)
    for r in results:
        print(f"{r['rank']:>3}  {r['file']}  score={r.get('score_0_100')}  "
              f"face_w={r.get('face_width_px')}  eyes={r.get('eyes_found')}  "
              f"unknown={r.get('unknown_components')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
