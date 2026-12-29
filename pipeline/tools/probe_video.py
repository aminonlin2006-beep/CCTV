#!/usr/bin/env python3
"""Probe a real DVR file with ffprobe and diff it against the DVR profile.

Reports measured facts only: codec, size, fps, duration, frame count,
average video bitrate (from packet sizes), GOP / keyframe spacing,
picture-type mix and per-second bitrate variation (CBR check).
Nothing here guesses what the DVR was set to; the profile is only the
expected side of the diff.
"""
import argparse
import json
import math
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path


def run_ffprobe(args):
    out = subprocess.run(
        ["ffprobe", "-v", "error", *args],
        capture_output=True, text=True, check=True,
    )
    return json.loads(out.stdout)


def probe(path: Path) -> dict:
    meta = run_ffprobe([
        "-show_format", "-show_streams", "-of", "json", str(path),
    ])
    frames = run_ffprobe([
        "-select_streams", "v:0", "-show_frames",
        "-show_entries",
        "frame=pts_time,pkt_pts_time,pict_type,key_frame,pkt_size,width,height",
        "-of", "json", str(path),
    ]).get("frames", [])
    return {"meta": meta, "frames": frames}


def gop_stats(key_indices, total_frames):
    """GOP lengths (in frames) between successive keyframes."""
    if not key_indices:
        return {"keyframe_count": 0, "gop_frames": [], "gop_min": None,
                "gop_max": None, "gop_mean": None, "gop_median": None,
                "trailing_frames_after_last_keyframe": total_frames}
    gops = [b - a for a, b in zip(key_indices, key_indices[1:])]
    return {
        "keyframe_count": len(key_indices),
        "keyframe_indices_first20": key_indices[:20],
        "gop_frames": gops,
        "gop_min": min(gops) if gops else None,
        "gop_max": max(gops) if gops else None,
        "gop_mean": round(statistics.mean(gops), 3) if gops else None,
        "gop_median": statistics.median(gops) if gops else None,
        "trailing_frames_after_last_keyframe":
            total_frames - key_indices[-1] if key_indices else total_frames,
    }


def analyse(path: Path, profile: dict | None) -> dict:
    raw = probe(path)
    fmt = raw["meta"].get("format", {})
    streams = raw["meta"].get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if video is None:
        raise SystemExit(f"no video stream in {path}")
    frames = raw["frames"]

    def ftime(fr):
        for k in ("pts_time", "pkt_pts_time"):
            if fr.get(k) is not None:
                return float(fr[k])
        return None

    times = [t for t in (ftime(f) for f in frames) if t is not None]
    duration = float(video.get("duration") or fmt.get("duration") or 0)
    if not duration and len(times) > 1:
        duration = max(times) - min(times)
    pkt_bytes = sum(int(f.get("pkt_size") or 0) for f in frames)
    avg_video_bps = (pkt_bytes * 8 / duration) if duration else None

    key_idx = [i for i, f in enumerate(frames) if int(f.get("key_frame") or 0)]
    pict = {}
    for f in frames:
        pict[f.get("pict_type", "?")] = pict.get(f.get("pict_type", "?"), 0) + 1

    # Per-second video bitrate -> how constant is the claimed CBR?
    per_sec = {}
    if times:
        t0 = min(times)
        for f in frames:
            t = ftime(f)
            if t is None:
                continue
            sec = int(t - t0)
            per_sec[sec] = per_sec.get(sec, 0) + int(f.get("pkt_size") or 0)
    sec_kbps = [v * 8 / 1000 for _, v in sorted(per_sec.items())]
    cbr = None
    if len(sec_kbps) > 2:
        mean = statistics.mean(sec_kbps)
        sd = statistics.pstdev(sec_kbps)
        cbr = {
            "per_second_video_kbps_mean": round(mean, 1),
            "per_second_video_kbps_min": round(min(sec_kbps), 1),
            "per_second_video_kbps_max": round(max(sec_kbps), 1),
            "per_second_video_kbps_stdev": round(sd, 1),
            "coefficient_of_variation": round(sd / mean, 4) if mean else None,
        }

    def fps_of(s, key="r_frame_rate"):
        v = s.get(key)
        if v and v != "0/0":
            return float(Fraction(v))
        return None

    # Measured fps from frame timestamps beats container averages, which
    # a remux can skew (e.g. 300 frames in an 11.961 s MP4 header).
    measured_fps = None
    if len(times) > 1 and max(times) > min(times):
        measured_fps = round((len(times) - 1) / (max(times) - min(times)), 3)

    start = float(fmt.get("start_time") or video.get("start_time") or 0)
    result = {
        "file": path.name,
        "container": fmt.get("format_name"),
        "file_size_bytes": int(fmt.get("size") or path.stat().st_size),
        "start_time_epoch": start,
        "start_time_utc": datetime.fromtimestamp(start, timezone.utc).isoformat()
        if start > 1_000_000_000 else None,
        "duration_s": round(duration, 3),
        "video": {
            "codec": video.get("codec_name"),
            "profile": video.get("profile"),
            "level": video.get("level"),
            "width": video.get("width"),
            "height": video.get("height"),
            "coded_width": video.get("coded_width"),
            "coded_height": video.get("coded_height"),
            "pix_fmt": video.get("pix_fmt"),
            "fps": measured_fps if measured_fps else fps_of(video),
            "fps_r_frame_rate": fps_of(video),
            "fps_avg_frame_rate": fps_of(video, "avg_frame_rate"),
            "fps_measured_from_pts": measured_fps,
            "has_b_frames": video.get("has_b_frames"),
            "declared_bit_rate_bps": int(video["bit_rate"])
            if video.get("bit_rate") else None,
            "measured_avg_video_bitrate_kbps":
                round(avg_video_bps / 1000, 1) if avg_video_bps else None,
            "frame_count_measured": len(frames),
            "pict_type_counts": pict,
            "bits_per_pixel_per_frame_measured":
                round(avg_video_bps / (video["width"] * video["height"]
                                       * fps_of(video)), 5)
                if avg_video_bps and fps_of(video) else None,
        },
        "audio": None if audio is None else {
            "codec": audio.get("codec_name"),
            "sample_rate": audio.get("sample_rate"),
            "channels": audio.get("channels"),
            "bit_rate_bps": int(audio["bit_rate"])
            if audio.get("bit_rate") else None,
        },
        "format_bit_rate_kbps": round(int(fmt["bit_rate"]) / 1000, 1)
        if fmt.get("bit_rate") else None,
        "gop": gop_stats(key_idx, len(frames)),
        "cbr_check": cbr,
    }

    if profile:
        rec = profile["recording"]
        v = result["video"]
        diffs = []

        def cmp(field, expected, actual, tol=None):
            ok = (actual is not None and abs(actual - expected) <= tol) \
                if tol is not None else actual == expected
            diffs.append({"field": field, "dvr_setting": expected,
                          "file_measured": actual, "match": bool(ok)})

        cmp("codec", rec["codec_name_expected"], v["codec"])
        cmp("width", rec["width"], v["width"])
        cmp("height", rec["height"], v["height"])
        cmp("fps", rec["frame_rate_fps"], v["fps"], tol=0.1)
        # CBR target vs measured average: allow encoder tolerance, report raw.
        cmp("video_bitrate_kbps", rec["video_bitrate_kbps"],
            v["measured_avg_video_bitrate_kbps"], tol=rec["video_bitrate_kbps"] * 0.15)
        result["profile_id"] = profile.get("profile_id")
        result["diff_vs_dvr_settings"] = diffs
        result["all_match"] = all(d["match"] for d in diffs)
    return result


def to_markdown(r: dict) -> str:
    v, g = r["video"], r["gop"]
    lines = [
        f"## {r['file']}",
        "",
        f"- کانتینر: `{r['container']}` | حجم: {r['file_size_bytes']} بایت | "
        f"مدت: {r['duration_s']} ثانیه | شروع (UTC): {r['start_time_utc']}",
        f"- ویدئو: {v['codec']} {v['profile']}، {v['width']}×{v['height']} "
        f"(coded {v['coded_width']}×{v['coded_height']})، {v['pix_fmt']}، "
        f"{v['fps']} fps، B-frame: {v['has_b_frames']}",
        f"- فریم اندازه‌گیری‌شده: {v['frame_count_measured']} | "
        f"انواع تصویر: {v['pict_type_counts']}",
        f"- بیت‌ریت متوسط ویدئو (از اندازهٔ پکت‌ها): "
        f"**{v['measured_avg_video_bitrate_kbps']} kbps** | "
        f"کل فایل: {r['format_bit_rate_kbps']} kbps | "
        f"bit/pixel/frame: {v['bits_per_pixel_per_frame_measured']}",
        f"- GOP: {g['keyframe_count']} فریم کلیدی، فاصلهٔ فریم‌های کلیدی "
        f"min={g['gop_min']} max={g['gop_max']} mean={g['gop_mean']} "
        f"median={g['gop_median']} فریم",
    ]
    if r.get("audio"):
        a = r["audio"]
        lines.append(f"- صدا: {a['codec']}، {a['sample_rate']} Hz، "
                     f"{a['channels']} کانال، {a['bit_rate_bps']} bps")
    if r.get("cbr_check"):
        c = r["cbr_check"]
        lines.append(
            f"- بررسی CBR (بیت‌ریت ویدئو در هر ثانیه): میانگین "
            f"{c['per_second_video_kbps_mean']}، min {c['per_second_video_kbps_min']}، "
            f"max {c['per_second_video_kbps_max']}، انحراف معیار "
            f"{c['per_second_video_kbps_stdev']} kbps، "
            f"CV={c['coefficient_of_variation']}")
    if r.get("diff_vs_dvr_settings"):
        lines += ["", "| فیلد | تنظیم DVR | اندازه‌گیری فایل | تطابق |",
                  "|---|---|---|---|"]
        for d in r["diff_vs_dvr_settings"]:
            lines.append(f"| {d['field']} | {d['dvr_setting']} | "
                         f"{d['file_measured']} | {'✓' if d['match'] else '✗'} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--profile", type=Path,
                    default=Path(__file__).resolve().parent.parent
                    / "config" / "source_profile.json")
    ap.add_argument("--out-json", type=Path)
    ap.add_argument("--out-md", type=Path)
    args = ap.parse_args(argv)
    profile = json.loads(args.profile.read_text(encoding="utf-8")) \
        if args.profile and args.profile.exists() else None
    results = [analyse(p, profile) for p in args.files]
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2),
                                 encoding="utf-8")
    md = "# گزارش FFprobe فایل‌های واقعی\n\n" + "\n".join(
        to_markdown(r) for r in results)
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
