#!/usr/bin/env python3
"""Extract frames from a DVR file, preserving the source timestamp of each.

Every output PNG is named with its source frame index and PTS, and a
manifest (CSV + JSON) records frame index, absolute PTS, time relative to
the file start, picture type and keyframe flag. Frames are decoded as-is:
no scaling, no enhancement. This is the raw layer (00_raw).
"""
import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_video import run_ffprobe  # noqa: E402


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def list_frames(path: Path):
    data = run_ffprobe([
        "-select_streams", "v:0", "-show_frames",
        "-show_entries", "frame=pts_time,pict_type,key_frame,pkt_size",
        "-of", "json", str(path),
    ])
    frames = data.get("frames", [])
    for i, f in enumerate(frames):
        f["index"] = i
        f["pts_time"] = float(f["pts_time"]) if f.get("pts_time") else None
    return frames


def choose(frames, every, keyframes_only, start_s, end_s):
    if not frames:
        return []
    t0 = frames[0]["pts_time"] or 0.0
    picked = []
    for f in frames:
        rel = (f["pts_time"] - t0) if f["pts_time"] is not None else None
        if start_s is not None and (rel is None or rel < start_s):
            continue
        if end_s is not None and (rel is None or rel > end_s):
            continue
        if keyframes_only and not int(f.get("key_frame") or 0):
            continue
        if every and f["index"] % every != 0:
            continue
        picked.append(f)
    return picked


def extract(path: Path, out_dir: Path, every=25, keyframes_only=False,
            start_s=None, end_s=None, indices=None):
    frames = list_frames(path)
    if indices is not None:
        wanted = set(indices)
        picked = [f for f in frames if f["index"] in wanted]
    else:
        picked = choose(frames, every, keyframes_only, start_s, end_s)
    if not picked:
        raise SystemExit("no frames selected")
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = frames[0]["pts_time"] or 0.0

    select = "+".join(f"eq(n\\,{f['index']})" for f in picked)
    tmp_pattern = str(out_dir / ".tmp_%06d.png")
    cmd = ["ffmpeg", "-v", "info", "-i", str(path),
           "-vf", f"select='{select}',showinfo",
           "-fps_mode", "vfr", tmp_pattern, "-y"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"ffmpeg failed:\n{proc.stderr[-3000:]}")
    # showinfo lines carry the PTS of each emitted frame, in order.
    shown = re.findall(r"showinfo.*?n:\s*(\d+).*?pts_time:([0-9.]+)",
                       proc.stderr)
    tmp_files = sorted(out_dir.glob(".tmp_*.png"))
    if len(tmp_files) != len(picked):
        raise SystemExit(
            f"expected {len(picked)} frames, ffmpeg wrote {len(tmp_files)}")

    manifest = []
    for f, tmp in zip(picked, tmp_files):
        rel = (f["pts_time"] - t0) if f["pts_time"] is not None else None
        name = (f"frame_{f['index']:06d}_rel{int(round(rel * 1000)):08d}ms"
                f"_{f.get('pict_type', 'X')}.png")
        tmp.rename(out_dir / name)
        manifest.append({
            "file": name,
            "frame_index": f["index"],
            "pts_time_epoch_s": f["pts_time"],
            "relative_time_s": round(rel, 3) if rel is not None else None,
            "pict_type": f.get("pict_type"),
            "key_frame": int(f.get("key_frame") or 0),
            "pkt_size_bytes": int(f.get("pkt_size") or 0),
            "layer": "00_raw",
            "processing": "none (decoded as-is)",
        })
    meta = {
        "source_file": path.name,
        "source_sha256": sha256_of(path),
        "source_frame_count": len(frames),
        "extracted_count": len(manifest),
        "selection": {"every_nth": every, "keyframes_only": keyframes_only,
                      "start_s": start_s, "end_s": end_s,
                      "explicit_indices": indices},
        "showinfo_emitted": len(shown),
        "frames": manifest,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out_dir / "manifest.csv").open("w", newline="",
                                         encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(manifest[0].keys()))
        w.writeheader()
        w.writerows(manifest)
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--every", type=int, default=25,
                    help="every Nth frame (25 = 1 fps at 25 fps source)")
    ap.add_argument("--keyframes-only", action="store_true")
    ap.add_argument("--start", type=float, help="relative seconds")
    ap.add_argument("--end", type=float, help="relative seconds")
    ap.add_argument("--indices", help="comma-separated explicit frame indices")
    args = ap.parse_args(argv)
    indices = [int(x) for x in args.indices.split(",")] if args.indices else None
    meta = extract(args.video, args.out, every=args.every,
                   keyframes_only=args.keyframes_only,
                   start_s=args.start, end_s=args.end, indices=indices)
    print(f"extracted {meta['extracted_count']} raw frames "
          f"from {meta['source_file']} -> {args.out} "
          f"(manifest.json/csv with PTS)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
