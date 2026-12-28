"""Measured facts about a recording: container, GOP, timestamps, real bitrate, slice QP, observed luma range."""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import numpy as np

from .util import PipelineError, run, sha256_file


def frame_table(path) -> list[dict]:
    """One row per decoded frame in presentation order; row number = frame index used everywhere."""
    out = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
               "frame=pts_time,best_effort_timestamp_time,pict_type,key_frame,pkt_size", "-of", "json", str(path)], "reading frames")
    rows = []
    for i, f in enumerate(json.loads(out or "{}").get("frames", [])):
        t = f.get("pts_time") or f.get("best_effort_timestamp_time")
        rows.append({"index": i, "pts_time": float(t) if t not in (None, "N/A") else None, "type": f.get("pict_type", "?"),
                     "key": bool(int(f.get("key_frame", 0))), "bytes": int(f.get("pkt_size") or 0)})
    if not rows:
        raise PipelineError(f"no decodable video frame in {path}")
    return rows


def slice_qp(path, codec, seconds=20) -> dict | None:
    """Slice-level QP from the HEVC headers (blocks may still differ through cu_qp_delta)."""
    if codec != "hevc":
        return None
    p = subprocess.run(["ffmpeg", "-hide_banner", "-t", str(seconds), "-i", str(path), "-map", "0:v:0", "-c", "copy",
                        "-bsf:v", "trace_headers", "-f", "null", "-"], capture_output=True)
    init, qps, delta_on = 0, [], None
    for m in re.finditer(r"(init_qp_minus26|slice_qp_delta|cu_qp_delta_enabled_flag)\s+\S+\s*=\s*(-?\d+)", p.stderr.decode(errors="replace")):
        k, v = m.group(1), int(m.group(2))
        if k == "init_qp_minus26":
            init = v
        elif k == "slice_qp_delta":
            qps.append(26 + init + v)
        else:
            delta_on = bool(v)
    if not qps:
        return None
    return {"slices": len(qps), "min": min(qps), "median": float(np.median(qps)), "max": max(qps), "per_block_qp_varies": delta_on, "seconds_read": seconds}


def probe(path) -> tuple[dict, list[dict]]:
    path = Path(path)
    if not path.is_file():
        raise PipelineError(f"input not found: {path}")
    d = json.loads(run(["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)], f"ffprobe on {path.name}"))
    vs = [s for s in d.get("streams", []) if s.get("codec_type") == "video"]
    if not vs:
        raise PipelineError(f"no video stream in {path.name}")
    v, rows = vs[0], frame_table(path)
    t = np.array([np.nan if r["pts_time"] is None else r["pts_time"] for r in rows])
    dt = np.diff(t)
    ok = len(dt) > 0 and np.isfinite(dt).all()
    med = float(np.median(dt)) if ok else None
    irregular = int((np.abs(dt - med) > 0.1 * med).sum()) if ok and med > 0 else None
    keys = [r["index"] for r in rows if r["key"]]
    gop = np.diff(keys)
    video_bytes = sum(r["bytes"] for r in rows)
    dur = float(t[-1] - t[0] + med) if ok and med else float(d["format"].get("duration", 0)) or None
    sizes = {k: float(np.mean([r["bytes"] for r in rows if r["type"] == k])) for k in sorted({r["type"] for r in rows})}
    info = {
        "file": path.name, "bytes": path.stat().st_size, "sha256": sha256_file(path), "container": d["format"].get("format_name"),
        "codec": v.get("codec_name"), "profile": v.get("profile"), "width": v.get("width"), "height": v.get("height"),
        "pixel_format": v.get("pix_fmt"), "color_range_tag": v.get("color_range"), "color_space_tag": v.get("color_space"),
        "color_primaries_tag": v.get("color_primaries"), "color_transfer_tag": v.get("color_transfer"),
        "declared_fps": v.get("avg_frame_rate"), "measured_fps": round(1 / med, 4) if med else None,
        "frame_rate_mode": None if irregular is None else ("constant" if irregular == 0 else "variable"), "irregular_intervals": irregular,
        "timestamps_monotonic": bool((dt > 0).all()) if ok else None, "first_pts": rows[0]["pts_time"], "last_pts": rows[-1]["pts_time"],
        "duration_s": dur, "frame_count": len(rows), "video_kbps_measured": round(video_bytes * 8 / dur / 1000, 1) if dur else None,
        "gop": {"keyframes": len(keys), "interval_min": int(gop.min()) if len(gop) else None, "interval_max": int(gop.max()) if len(gop) else None,
                "pattern_start": "".join(r["type"] for r in rows[:60]), "mean_bytes_by_type": sizes},
        "slice_qp": slice_qp(path, v.get("codec_name")),
        "audio_streams": sum(s.get("codec_type") == "audio" for s in d["streams"]),
    }
    return info, rows
