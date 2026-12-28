"""Exact frame access. Works on the decoded Y/U/V planes; RGB is only ever a derived view."""
from __future__ import annotations

import csv
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .util import PipelineError, run, sha256_bytes


@dataclass
class Frame:
    index: int
    y: np.ndarray
    u: np.ndarray
    v: np.ndarray

    @property
    def sha256(self):
        return sha256_bytes(self.y.tobytes() + self.u.tobytes() + self.v.tobytes())


def frame_id(source_sha, index):
    return f"{source_sha[:8]}_f{index:06d}"


def read(path, w, h, start=0, end=None, step=1, wanted=None):
    """Yield Frames by exact decode index. No scaling, no frame dropping or duplication."""
    if w % 2 or h % 2:
        raise PipelineError("odd frame size is not supported for 4:2:0 video")
    if wanted is not None:
        idx = sorted(set(int(i) for i in wanted))
        if not idx:
            return
        sel = "+".join(f"eq(n,{i})" for i in idx)
    else:
        sel = f"gte(n,{start})*not(mod(n-{start},{step}))" + (f"*lte(n,{end})" if end is not None else "")
        idx = None
    last = idx[-1] if idx else end
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-map", "0:v:0", "-vf", f"select='{sel}'", "-fps_mode", "passthrough"]
    if last is not None:
        n = len(idx) if idx else (last - start) // step + 1
        cmd += ["-frames:v", str(n)]
    p = subprocess.Popen(cmd + ["-pix_fmt", "yuv420p", "-f", "rawvideo", "-"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    size, k = w * h * 3 // 2, 0
    try:
        while True:
            b = p.stdout.read(size)
            if len(b) < size:
                break
            a = np.frombuffer(b, np.uint8)
            q = w * h
            yield Frame(idx[k] if idx else start + k * step, a[:q].reshape(h, w), a[q:q + q // 4].reshape(h // 2, w // 2), a[q + q // 4:].reshape(h // 2, w // 2))
            k += 1
    finally:
        p.stdout.close()
        err = p.stderr.read().decode(errors="replace").strip()
        p.stderr.close()
        p.wait()
    if k == 0:
        raise PipelineError(f"no frame decoded from {path}: {err[-400:] or 'selection is outside the file'}")
    if idx and k != len(idx):
        raise PipelineError(f"asked for {len(idx)} frames, decoded {k}; some indices are outside the file")


def decide_color(info, sample: list[Frame], cfg) -> dict:
    """The recorder's tags can be wrong, so compare the range tag with the values actually present."""
    y = np.concatenate([f.y.ravel() for f in sample])
    outside = float(((y < 16) | (y > 235)).mean())
    rng, why = cfg["range"], "set in config"
    if rng == "auto":
        # reading as "limited" clips everything outside 16..235; prefer the reading that throws no recorded value away
        full = info["color_range_tag"] == "pc" or outside > 0.0005
        rng, why = ("full" if full else "limited"), f"tag={info['color_range_tag']}, {100 * outside:.2f}% of luma lies outside 16..235"
    mat, mwhy = cfg["matrix"], "set in config"
    if mat == "auto":
        tag = info["color_space_tag"]
        mat = "bt709" if tag == "bt709" else "bt601"
        mwhy = f"tag={tag}" if tag in ("bt709", "smpte170m", "bt470bg") else f"tag={tag}: ASSUMED bt601, absolute hue is approximate"
    return {"range": rng, "range_reason": why, "luma_min": int(y.min()), "luma_max": int(y.max()), "matrix": mat, "matrix_reason": mwhy}


def to_rgb(f: Frame, color, box=None, scale=1, center=None) -> np.ndarray:
    """Float RGB (0..1), one single resampling. box=(x,y,w,h) in luma pixels, or center=(cx,cy) with box=(_, _, w, h)."""
    H, W = f.y.shape
    if center is None:
        x, y, w, h = box or (0, 0, W, H)
    else:
        w, h = box[2:]
        x, y = center[0] - w / 2, center[1] - h / 2
    s, N = scale, (int(round(w * scale)), int(round(h * scale)))
    flag = cv2.INTER_LINEAR if s == 1 and float(x).is_integer() and float(y).is_integer() else cv2.INTER_LANCZOS4
    M = np.float64([[s, 0, s * (0.5 - x) - 0.5], [0, s, s * (0.5 - y) - 0.5]])
    # 4:2:0 chroma, left-sited horizontally as in HEVC default: luma x = 2*cx, luma y = 2*cy + 0.5
    Mc = np.float64([[2 * s, 0, s * (0.5 - x) - 0.5], [0, 2 * s, s * (1.0 - y) - 0.5]])
    Y = cv2.warpAffine(f.y.astype(np.float32), M, N, flags=flag, borderMode=cv2.BORDER_REPLICATE)
    U, V = (cv2.warpAffine(p.astype(np.float32) - 128, Mc, N, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE) for p in (f.u, f.v))
    if color["range"] == "limited":
        Y, U, V = (Y - 16) * 255 / 219, U * 255 / 224, V * 255 / 224
    kr, kb = (0.2126, 0.0722) if color["matrix"] == "bt709" else (0.299, 0.114)
    R, B = Y + 2 * (1 - kr) * V, Y + 2 * (1 - kb) * U
    G = (Y - kr * R - kb * B) / (1 - kr - kb)
    return (np.dstack([R, G, B]) / 255).astype(np.float32)


def save_png(path, rgb, text=None):
    """8-bit PNG view of a float RGB image. `text` is burnt in on an added strip, never over image content."""
    im = (np.clip(rgb, 0, 1)[..., ::-1] * 255).round().astype(np.uint8)
    if text:
        s = max(0.35, min(0.6, im.shape[1] / 900))
        bar = np.zeros((26, im.shape[1], 3), np.uint8)
        cv2.putText(bar, text, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, s, (0, 255, 255), 1, cv2.LINE_AA)
        im = np.vstack([im, bar])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), im):
        raise PipelineError(f"could not write {path}")


def extract(path, info, rows, color, outdir, wanted) -> list[dict]:
    """Bit-exact FFV1 copy of the wanted frames + PNG views + CSV with ids, timestamps and plane hashes."""
    outdir = Path(outdir)
    (outdir / "frames_png").mkdir(parents=True, exist_ok=True)
    w, h, table = info["width"], info["height"], []
    raw = outdir / "frames_raw_ffv1.mkv"
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-nostdin", "-n", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}", "-r", "25", "-i", "-",
                            "-c:v", "ffv1", "-level", "3", "-slicecrc", "1", str(raw)], stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    for k, f in enumerate(read(path, w, h, wanted=wanted)):
        enc.stdin.write(f.y.tobytes() + f.u.tobytes() + f.v.tobytes())
        r, fid = rows[f.index], frame_id(info["sha256"], f.index)
        save_png(outdir / "frames_png" / f"{fid}.png", to_rgb(f, color))
        table.append({"frame_id": fid, "index": f.index, "pts_time": r["pts_time"], "type": r["type"], "bytes": r["bytes"],
                      "width": w, "height": h, "planes_sha256": f.sha256, "raw_file": raw.name, "raw_position": k,
                      "source_file": info["file"], "source_sha256": info["sha256"], "label": "SOURCE-OBSERVED"})
    enc.stdin.close()
    err = enc.stderr.read().decode(errors="replace")
    if enc.wait():
        raise PipelineError(f"writing the lossless copy failed: {err[-400:]}")
    for a, f in zip(table, read(raw, w, h), strict=True):  # read back: the copy must be bit-identical
        if f.sha256 != a["planes_sha256"]:
            raise PipelineError(f"lossless copy differs from source at frame {a['index']}")
    with open(outdir / "frames.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, table[0].keys())
        wr.writeheader()
        wr.writerows(table)
    return table
