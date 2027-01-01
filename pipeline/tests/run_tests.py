#!/usr/bin/env python3
"""Stdlib test runner (no pytest needed): python3 pipeline/tests/run_tests.py"""
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

TOOLS = Path(__file__).resolve().parent.parent / "tools"
sys.path.insert(0, str(TOOLS))
import extract_frames  # noqa: E402
import probe_video  # noqa: E402
import select_complementary  # noqa: E402
from face_quality import weighted_score  # noqa: E402

passed = failed = 0


def check(name, cond):
    global passed, failed
    print(("PASS " if cond else "FAIL ") + name)
    passed, failed = passed + bool(cond), failed + (not cond)


g = probe_video.gop_stats([0, 50, 100, 150], 175)
check("gop intervals", g["gop_frames"] == [50, 50, 50] and g["gop_mean"] == 50)
check("gop empty", probe_video.gop_stats([], 10)["gop_mean"] is None)
score, unknown = weighted_score(
    {"sharpness": 1, "blur": 1, "face_size": 1, "exposure": 1,
     "angle": None, "occlusion": 1})
check("unknown component renormalised, not zeroed",
      score == 100.0 and unknown == ["angle"])

entries = [
    {"file": "frame_000000_rel00000000ms_I.png", "score_0_100": 90,
     "components": {"angle": 0.9, "sharpness": 0.8}},
    {"file": "frame_000001_rel00000040ms_P.png", "score_0_100": 89,
     "components": {"angle": 0.9, "sharpness": 0.8}},
    {"file": "frame_000125_rel00005000ms_P.png", "score_0_100": 80,
     "components": {"angle": 0.2, "sharpness": 0.5}},
]
selected, _ = select_complementary.select(entries, count=2)
files = [s["file"] for s in selected]
check("complementary selection prefers diversity over near-duplicate",
      "frame_000125_rel00005000ms_P.png" in files
      and "frame_000001_rel00000040ms_P.png" not in files)


def test_irregular_pts(td):
    # A compact distribution, not a reconstruction of the DAV timeline.
    # 0, 40, 40, 120, 120, ..., 2280, 2280, then regular 40 ms steps.
    epoch = 1797990600
    ms = [0] + [t for t in range(40, 2281, 80) for _ in range(2)]
    ms.extend(range(2320, 7160, 40))
    clip = td / "irregular.mkv"
    # Each frame carries its index as a distinct RGB value, even at equal PTS.
    pixels = b"".join(bytes([i, 90, 180]) * (32 * 24) for i in range(len(ms)))
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
        "-video_size", "32x24", "-framerate", "25", "-i", "pipe:0",
        "-vf", f"setpts='{epoch}/TB+if(gt(N,58),N-1,max(0,2*ceil(N/2)-1))'",
        "-fps_mode", "passthrough", "-c:v", "ffv1", "-pix_fmt", "bgr0",
        str(clip)], input=pixels, check=True)
    probe = extract_frames.list_frames(clip)
    expected = [(epoch * 1000 + t) / 1000 for t in ms]
    if [f["pts_time"] for f in probe] != expected:
        raise AssertionError("fixture lost the 29 duplicate PTS or 28 gaps of 80 ms")

    # Same frame count, one wrong timestamp. No output may be published.
    wrong = [dict(f) for f in probe]
    wrong[2].update(pts=epoch * 1000 + 41, pts_time=epoch + 0.041)
    bad = td / "mismatch"
    with patch.object(extract_frames, "list_frames", return_value=wrong):
        try:
            extract_frames.extract(clip, bad, indices=[1, 2, 3])
        except SystemExit as exc:
            check("one-tick PTS mismatch stops before publishing",
                  "PTS mismatch" in str(exc) and "frame 2" in str(exc)
                  and not list(bad.glob("*")))
        else:
            check("one-tick PTS mismatch stops before publishing", False)

    out = td / "irregular"
    meta = extract_frames.extract(clip, out, every=1)
    rows = meta["frames"]
    check("ordered PTS including 29 repeats and 28 gaps of 80 ms",
          meta["extracted_count"] == meta["showinfo_emitted"] == len(ms)
          and [r["frame_index"] for r in rows] == list(range(len(ms)))
          and [r["pts_time_epoch_s"] for r in rows] == expected
          and [r["relative_time_s"] for r in rows] == [t / 1000 for t in ms])
    check("exact source ticks and time base",
          [r.get("pts_ticks") for r in rows] == [epoch * 1000 + t for t in ms]
          and all(r.get("time_base") == "1/1000" for r in rows))
    with (out / "manifest.csv").open(newline="", encoding="utf-8") as fh:
        csv_rows = list(csv.DictReader(fh))
    check("both manifests agree on every frame",
          json.loads((out / "manifest.json").read_text(encoding="utf-8")) == meta
          and csv_rows == [{k: str(v) for k, v in r.items()} for r in rows])
    pngs = b"".join((out / r["file"]).read_bytes() for r in rows)
    decoded = subprocess.run([
        "ffmpeg", "-v", "error", "-f", "image2pipe", "-c:v", "png",
        "-i", "pipe:0", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"],
        input=pngs, stdout=subprocess.PIPE, check=True)
    check("one distinct PNG per index in source pixel order",
          len(list(out.glob("*.png"))) == len(ms) and decoded.stdout == pixels)
    pair = extract_frames.extract(clip, td / "pair", every=1,
                                  start_s=0.04, end_s=0.04)
    check("inclusive window preserves both equal PTS at nonzero start",
          pair["frames"] == rows[1:3])
    indices = [i for i in range(len(ms)) if i % 7]
    sparse = extract_frames.extract(clip, td / "sparse", indices=indices)
    check("154 sparse selections keep original PTS and frame indices",
          len(indices) == 154 and sparse["frames"] == [rows[i] for i in indices])

    # Synthetic log faults are independent of FFmpeg's actual output.
    prefix = "[Parsed_showinfo_1 @ 0x1] "
    header = prefix + "config in time_base: 1/1000, frame_rate: 25/1\n"
    # CAM3 indices 1276 -> 1277 move backwards by 280 ms, in decode order.
    backward = [dict(probe[0], index=i, pts=t) for i, t in
                [(1276, 1797990651280), (1277, 1797990651000)]]
    log = (header + prefix + "n: 0 pts:1797990651280 pts_time:1797990651.28\n"
           + prefix + "n: 1 pts:1797990651000 pts_time:1797990651\n")
    check("accept a backwards step when both decoders agree",
          extract_frames.validate_showinfo(log, backward) == 2)

    first = prefix + f"n: 0 pts: {epoch * 1000 + 40} pts_time:1.798e+09\n"
    for label, second, message in [
            ("missing row", "", "expected 2 showinfo frames"),
            ("duplicate ordinal", first, "order mismatch"),
            ("missing timestamp", prefix + "n: 1 pts: NOPTS\n", "PTS mismatch")]:
        try:
            extract_frames.validate_showinfo(header + first + second, probe[1:3])
        except SystemExit as exc:
            check("reject " + label, message in str(exc))
        else:
            check("reject " + label, False)


with tempfile.TemporaryDirectory() as td:
    test_irregular_pts(Path(td))


with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    vid = td / "synthetic_1080p25_1024k.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi",
         "-i", "testsrc2=size=1920x1080:rate=25:duration=2",
         "-c:v", "libx265", "-b:v", "1024k", "-maxrate", "1024k",
         "-bufsize", "2048k", "-g", "50", "-pix_fmt", "yuv420p",
         str(vid), "-y"], check=True)
    profile = json.loads((TOOLS.parent / "config" / "source_profile.json")
                         .read_text(encoding="utf-8"))
    r = probe_video.analyse(vid, profile)
    check("probe synthetic hevc 1080p25",
          r["video"]["codec"] == "hevc" and r["video"]["width"] == 1920
          and r["video"]["fps"] == 25
          and r["video"]["frame_count_measured"] == 50)
    diffs = {d["field"]: d["match"] for d in r["diff_vs_dvr_settings"]}
    check("probe diff vs DVR profile",
          diffs["codec"] and diffs["width"] and diffs["fps"])
    meta = extract_frames.extract(vid, td / "raw", every=25)
    check("extract preserves PTS/relative time",
          meta["extracted_count"] == 2
          and meta["frames"][1]["frame_index"] == 25
          and abs(meta["frames"][1]["relative_time_s"] - 1.0) < 0.05
          and (td / "raw" / "manifest.csv").exists())
    try:
        import face_quality
        frame = td / "raw" / meta["frames"][0]["file"]
        fq = face_quality.assess_image(frame, roi=(800, 300, 320, 320))
        check("face quality manual ROI",
              fq["roi_source"] == "manual" and fq["face_width_px"] == 320
              and 0 <= fq["score_0_100"] <= 100)
        fq2 = face_quality.assess_image(frame, whole_frame=True)
        check("whole-frame labelled not-a-face",
              fq2["roi_source"] == "whole_frame_NOT_A_FACE")
    except SystemExit as e:
        print(f"SKIP face quality (opencv missing): {e}")

print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
