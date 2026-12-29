"""Tests for the CCTV pipeline. Synthetic H.265 only; no face data.

Run: python3 -m pytest pipeline/tests -q   (needs ffmpeg/ffprobe;
face-quality tests additionally need opencv + numpy and skip without)
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent.parent / "tools"
sys.path.insert(0, str(TOOLS))

import probe_video  # noqa: E402
import select_complementary  # noqa: E402
from face_quality import weighted_score  # noqa: E402


def test_gop_stats():
    g = probe_video.gop_stats([0, 50, 100, 150], 175)
    assert g["keyframe_count"] == 4
    assert g["gop_frames"] == [50, 50, 50]
    assert g["gop_mean"] == 50
    assert g["trailing_frames_after_last_keyframe"] == 25


def test_gop_stats_no_keyframes():
    g = probe_video.gop_stats([], 10)
    assert g["keyframe_count"] == 0
    assert g["gop_mean"] is None


def test_weighted_score_renormalises_unknown():
    # angle unknown -> excluded, not scored as zero
    score, unknown = weighted_score(
        {"sharpness": 1.0, "blur": 1.0, "face_size": 1.0,
         "exposure": 1.0, "angle": None, "occlusion": 1.0})
    assert score == 100.0
    assert unknown == ["angle"]


def test_select_complementary_prefers_diversity():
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
    assert "frame_000125_rel00005000ms_P.png" in files  # diverse, not dup
    assert "frame_000001_rel00000040ms_P.png" not in files


@pytest.fixture(scope="module")
def synthetic_h265(tmp_path_factory):
    """2 s, 1920x1080, 25 fps, H.265 CBR 1024 kbps, GOP 50 — DVR-like."""
    out = tmp_path_factory.mktemp("vid") / "synthetic_1080p25_1024k.mp4"
    cmd = ["ffmpeg", "-v", "error", "-f", "lavfi",
           "-i", "testsrc2=size=1920x1080:rate=25:duration=2",
           "-c:v", "libx265", "-b:v", "1024k", "-maxrate", "1024k",
           "-bufsize", "2048k", "-g", "50", "-pix_fmt", "yuv420p",
           str(out), "-y"]
    subprocess.run(cmd, check=True)
    return out


def test_probe_synthetic_matches_profile_shape(synthetic_h265):
    profile = json.loads((TOOLS.parent / "config" / "source_profile.json")
                         .read_text(encoding="utf-8"))
    r = probe_video.analyse(synthetic_h265, profile)
    assert r["video"]["codec"] == "hevc"
    assert (r["video"]["width"], r["video"]["height"]) == (1920, 1080)
    assert r["video"]["fps"] == 25
    assert r["video"]["frame_count_measured"] == 50
    assert abs(r["duration_s"] - 2.0) < 0.1
    assert r["gop"]["keyframe_count"] >= 1
    assert r["video"]["measured_avg_video_bitrate_kbps"] > 0
    diffs = {d["field"]: d["match"] for d in r["diff_vs_dvr_settings"]}
    assert diffs["codec"] and diffs["width"] and diffs["height"] \
        and diffs["fps"]


def test_extract_preserves_timestamp(synthetic_h265, tmp_path):
    import extract_frames
    meta = extract_frames.extract(synthetic_h265, tmp_path / "raw",
                                  every=25)
    assert meta["extracted_count"] == 2
    assert meta["frames"][0]["frame_index"] == 0
    assert meta["frames"][0]["relative_time_s"] == 0.0
    assert meta["frames"][1]["frame_index"] == 25
    assert abs(meta["frames"][1]["relative_time_s"] - 1.0) < 0.05
    assert (tmp_path / "raw" / "manifest.json").exists()
    assert (tmp_path / "raw" / meta["frames"][0]["file"]).exists()


def test_face_quality_on_synthetic_frame(synthetic_h265, tmp_path):
    cv2 = pytest.importorskip("cv2")
    import extract_frames
    import face_quality
    meta = extract_frames.extract(synthetic_h265, tmp_path / "raw",
                                  every=25)
    frame = tmp_path / "raw" / meta["frames"][0]["file"]
    r = face_quality.assess_image(frame, roi=(800, 300, 320, 320))
    assert r["roi_source"] == "manual"
    assert r["face_width_px"] == 320
    assert 0 <= r["score_0_100"] <= 100
    assert r["occlusion_is_proxy"] is True
    # whole-frame fallback must label itself not-a-face
    r2 = face_quality.assess_image(frame, whole_frame=True)
    assert r2["roi_source"] == "whole_frame_NOT_A_FACE"


def test_pick_yunet_face_rejects_giant_false_positives():
    import face_quality
    giant_wall = [1307.9, -3.6, 487.8, 494.9] + [0] * 10 + [0.9]
    real_face = [1012.3, 770.7, 39.8, 51.6] + [0] * 10 + [0.7]
    assert face_quality.pick_yunet_face([giant_wall, real_face]) is real_face
    assert face_quality.pick_yunet_face([giant_wall]) is None
    assert face_quality.pick_yunet_face([]) is None


def test_rank_key_face_beats_sharp_background():
    import face_quality
    background = {"roi_source": "whole_frame_NOT_A_FACE", "score_0_100": 96.62}
    face = {"roi_source": "yunet", "score_0_100": 72.46}
    assert sorted([background, face], key=face_quality.rank_key,
                  reverse=True)[0] is face
