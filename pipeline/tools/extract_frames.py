#!/usr/bin/env python3
"""Extract frames from a DVR file, preserving the source timestamp of each.

Every output PNG is named with its source frame index and relative time. A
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
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_video import run_ffprobe  # noqa: E402


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_time_base(value, source):
    try:
        base = Fraction(value)
    except (TypeError, ValueError, ZeroDivisionError) as exc:
        raise SystemExit(f"missing or invalid {source} time_base") from exc
    if base <= 0:
        raise SystemExit(f"invalid {source} time_base")
    return base


def list_frames(path: Path):
    data = run_ffprobe([
        "-select_streams", "v:0", "-show_frames",
        "-show_entries", "frame=pts,pict_type,key_frame,pkt_size:stream=time_base",
        "-of", "json", str(path),
    ])
    frames = data.get("frames", [])
    if not frames:
        return []
    streams = data.get("streams", [])
    if len(streams) != 1:
        raise SystemExit("expected one ffprobe video stream")
    base = parse_time_base(streams[0].get("time_base"), "ffprobe")
    for i, f in enumerate(frames):
        if not isinstance(f.get("pts"), int):
            raise SystemExit(f"missing PTS at source frame {i}")
        f["index"] = i
        f["time_base"] = base
        f["pts_time"] = float(f["pts"] * base)
        # Subtract ticks before conversion to avoid cancellation near Unix epochs.
        f["relative_time_s"] = float((f["pts"] - frames[0]["pts"]) * base)
    return frames


def choose(frames, every, keyframes_only, start_s, end_s):
    picked = []
    for f in frames:
        rel = f["relative_time_s"]
        if start_s is not None and rel < start_s:
            continue
        if end_s is not None and rel > end_s:
            continue
        if keyframes_only and not int(f.get("key_frame") or 0):
            continue
        if every and f["index"] % every != 0:
            continue
        picked.append(f)
    return picked


def validate_showinfo(log, picked):
    # pts_time may be rounded or printed in scientific notation at DVR epochs.
    prefix = r"\[Parsed_showinfo_\d+ @ [^\]\n]+\]\s+"
    bases = re.findall(prefix + r"config in time_base:\s*([^,\s]+)", log)
    if len(bases) != 1:
        raise SystemExit("expected one showinfo time_base")
    base = parse_time_base(bases[0], "showinfo")
    shown = re.findall(prefix + r"n:\s*(\d+)\s+pts:\s*(\S+)", log)
    if len(shown) != len(picked):
        raise SystemExit(f"expected {len(picked)} showinfo frames, got {len(shown)}")
    for pos, (f, (n, pts)) in enumerate(zip(picked, shown)):
        if int(n) != pos:
            raise SystemExit(f"showinfo order mismatch: expected n={pos}, got {n}")
        if (not re.fullmatch(r"-?\d+", pts)
                or int(pts) * base != f["pts"] * f["time_base"]):
            raise SystemExit(
                f"PTS mismatch at source frame {f['index']} (output {pos}): "
                f"ffprobe {f['pts']} * {f['time_base']}, showinfo {pts} * {base}")
    return len(shown)


def select_expression(picked):
    # A flat sum can exceed FFmpeg's expression depth on long selections.
    terms = [f"eq(n\\,{f['index']})" for f in picked]
    while len(terms) > 1:
        terms = ["(" + "+".join(terms[i:i + 8]) + ")"
                 for i in range(0, len(terms), 8)]
    return terms[0]


def decode_selected(path, tmp, picked, count):
    select = "1" if len(picked) == count else select_expression(picked)
    # Observe original timestamps first. Only the PNG muxer gets a unique
    # counter, so equal source PTS cannot collide or cause a frame drop.
    cmd = ["ffmpeg", "-v", "info", "-nostats", "-copyts", "-i", str(path),
           "-map", "0:v:0", "-vf", f"select='{select}',showinfo,settb=1/1,setpts=N",
           "-fps_mode", "passthrough", "-start_number", "0", str(tmp / "%06d.png")]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"ffmpeg failed:\n{proc.stderr[-3000:]}")
    emitted = validate_showinfo(proc.stderr, picked)
    files = [tmp / f"{i:06d}.png" for i in range(emitted)]
    if len(list(tmp.glob("*.png"))) != emitted or not all(p.is_file() for p in files):
        raise SystemExit(f"expected {emitted} consecutive PNGs from ffmpeg")
    return files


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
    manifest = []
    for f in picked:
        rel = f["relative_time_s"]
        name = (f"frame_{f['index']:06d}_rel{int(round(rel * 1000)):08d}ms"
                f"_{f.get('pict_type', 'X')}.png")
        manifest.append({
            "file": name,
            "frame_index": f["index"],
            "pts_ticks": f["pts"],
            "time_base": str(f["time_base"]),
            "pts_time_epoch_s": f["pts_time"],
            "relative_time_s": round(rel, 3),
            "pict_type": f.get("pict_type"),
            "key_frame": int(f.get("key_frame") or 0),
            "pkt_size_bytes": int(f.get("pkt_size") or 0),
            "layer": "00_raw",
            "processing": "none (decoded as-is)",
        })
    with TemporaryDirectory(dir=out_dir) as tmp:
        files = decode_selected(path, Path(tmp), picked, len(frames))
        for png, row in zip(files, manifest):
            png.rename(out_dir / row["file"])
    meta = {
        "source_file": path.name,
        "source_sha256": sha256_of(path),
        "source_frame_count": len(frames),
        "extracted_count": len(manifest),
        "selection": {"every_nth": every, "keyframes_only": keyframes_only,
                      "start_s": start_s, "end_s": end_s,
                      "explicit_indices": indices},
        "showinfo_emitted": len(files),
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
