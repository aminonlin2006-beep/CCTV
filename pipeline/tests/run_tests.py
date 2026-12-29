#!/usr/bin/env python3
"""Stdlib test runner (no pytest needed): python3 pipeline/tests/run_tests.py"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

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
