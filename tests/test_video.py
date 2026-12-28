"""Probe, exact extraction, compression indicators."""
import csv

import numpy as np
import pytest

from cctv_pipeline import artifacts
from cctv_pipeline.frames import Frame, decide_color, extract, read, to_rgb
from cctv_pipeline.probe import probe
from cctv_pipeline.util import PipelineError, sha256_file

AUTO = {"range": "auto", "matrix": "auto"}
LIM = {"range": "limited", "matrix": "bt601"}


def test_probe_measures_the_stream(probed):
    i, rows = probed
    assert (i["codec"], i["width"], i["height"], i["frame_count"]) == ("hevc", 320, 192, 40)
    assert i["frame_rate_mode"] == "constant" and i["measured_fps"] == pytest.approx(25, abs=0.7)
    assert i["gop"]["interval_max"] == 20 and i["gop"]["keyframes"] == 2
    assert i["slice_qp"]["slices"] == 40 and 10 <= i["slice_qp"]["median"] <= 40
    assert [r["index"] for r in rows] == list(range(40)) and i["timestamps_monotonic"]
    assert i["video_kbps_measured"] == pytest.approx(sum(r["bytes"] for r in rows) * 8 / i["duration_s"] / 1000, rel=0.01)


def test_variable_frame_rate_is_detected(vfr_clip):
    i, _ = probe(vfr_clip)
    assert i["frame_rate_mode"] == "variable" and i["frame_count"] == 15


def test_missing_and_broken_inputs_are_clear_errors(tmp_path):
    with pytest.raises(PipelineError, match="not found"):
        probe(tmp_path / "no.mkv")
    (tmp_path / "bad.mkv").write_bytes(b"not a video")
    with pytest.raises(PipelineError):
        probe(tmp_path / "bad.mkv")


def test_random_access_equals_sequential(clip):
    seq = {f.index: f.sha256 for f in read(clip, 320, 192)}
    assert len(seq) == 40
    assert {f.index: f.sha256 for f in read(clip, 320, 192, wanted=[33, 7, 21])} == {i: seq[i] for i in (7, 21, 33)}
    assert [f.index for f in read(clip, 320, 192, 3, 30, 9)] == [3, 12, 21, 30]
    with pytest.raises(PipelineError):
        list(read(clip, 320, 192, wanted=[5, 400]))


def test_extract_is_bit_exact_and_traceable(clip, probed, tmp_path):
    info, rows = probed
    before = sha256_file(clip)
    t = extract(clip, info, rows, LIM, tmp_path / "A", [5, 25, 26])
    src = {f.index: f.sha256 for f in read(clip, 320, 192)}
    back = [f.sha256 for f in read(tmp_path / "A/frames_raw_ffv1.mkv", 320, 192)]
    assert back == [src[5], src[25], src[26]] and len({r["frame_id"] for r in t}) == 3
    r = list(csv.DictReader(open(tmp_path / "A/frames.csv")))
    assert [float(q["pts_time"]) for q in r] == [rows[i]["pts_time"] for i in (5, 25, 26)]
    assert sha256_file(clip) == before


def _flat(y, u=128, v=128):
    return Frame(0, np.full((64, 64), y, np.uint8), np.full((32, 32), u, np.uint8), np.full((32, 32), v, np.uint8))


def test_color_range_never_clips_recorded_values():
    info = {"color_range_tag": "tv", "color_space_tag": None}
    assert decide_color(info, [_flat(120)], AUTO)["range"] == "limited"
    f = _flat(120)
    f.y[:8] = 3
    d = decide_color(info, [f], AUTO)
    assert d["range"] == "full" and "ASSUMED" in d["matrix_reason"]


def test_yuv_to_rgb_reference_values():
    assert np.allclose(to_rgb(_flat(235), LIM), 1, atol=0.005) and np.allclose(to_rgb(_flat(16), LIM), 0, atol=0.005)
    red = to_rgb(_flat(81, 90, 240), LIM)[20, 20]  # BT.601 pure red
    assert np.allclose(red, [1, 0, 0], atol=0.02)


def test_crop_and_centre_views_agree(clip):
    f = next(read(clip, 320, 192, wanted=[30]))
    a, b = to_rgb(f, LIM, (100, 60, 40, 40), 4), to_rgb(f, LIM, (0, 0, 40, 40), 4, (120.0, 80.0))
    assert a.shape == (160, 160, 3) and np.allclose(a, b, atol=1e-3)
    assert np.allclose(to_rgb(f, LIM, (100, 60, 40, 40)), to_rgb(f, LIM)[60:100, 100:140], atol=0.02)


def test_blockiness_reacts_to_a_coding_grid():
    y = np.random.default_rng(0).normal(128, 2, (128, 128))
    grid = np.kron(np.random.default_rng(1).normal(0, 10, (16, 16)), np.ones((8, 8)))
    assert artifacts.blockiness(y) == pytest.approx(1, abs=0.1) and artifacts.blockiness(y + grid) > 2
