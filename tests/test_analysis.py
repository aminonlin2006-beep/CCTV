"""Tracking, empty-scene light, quality ranking, multi-frame gate, metrics."""
import numpy as np
import pytest
from conftest import head_center

from cctv_pipeline import config, metrics, multiframe, quality, scene, track
from cctv_pipeline.frames import read, to_rgb
from cctv_pipeline.util import PipelineError

LIM = {"range": "limited", "matrix": "bt601"}
WALL = [[[10, 10], [310, 10], [310, 180], [10, 180]]]


@pytest.fixture(scope="module")
def fr(clip):
    return list(read(clip, 320, 192))


def test_tracker_follows_the_known_path(fr):
    cx, cy = head_center(30)
    p = track.follow(fr[20:], 10, (cx - 20, cy - 20, 40, 40))
    assert sorted(p) == list(range(20, 40))
    e = [np.hypot(p[n][0] - head_center(n)[0], p[n][1] - head_center(n)[1]) for n in p]
    assert max(e) < 0.6


def test_tracker_stops_when_the_head_is_gone(fr):
    cx, cy = head_center(20)
    p = track.follow(fr, 20, (cx - 20, cy - 20, 40, 40), 0.7)
    assert min(p) == 20


def test_light_field_makes_the_wall_neutral(fr):
    pl = scene.plate(fr[:20])
    L = scene.Light(pl, LIM, WALL)
    raw = to_rgb(fr[30], LIM)
    out = L.apply(raw, 0, 0)
    cast = lambda x: np.ptp(np.median(x[10:40, 230:310].reshape(-1, 3), 0))
    assert cast(raw) > 0.3 and cast(out) < 0.05
    big = L.apply(to_rgb(fr[30], LIM, (100, 60, 40, 40), 4), 100, 60, 4)  # same light at any crop and scale
    assert np.abs(big.mean((0, 1)) - out[60:100, 100:140].mean((0, 1))).max() < 0.02


def test_change_mask_finds_the_person_only(fr):
    pl = scene.plate(fr[:20])
    cx, cy = (int(v) for v in head_center(30))
    m = scene.change_mask(pl, fr[30])
    assert m[cy - 10:cy + 10, cx - 10:cx + 10].mean() > 0.8 and m[:, 230:].mean() < 0.02
    t = scene.texture_kept(pl, fr[30])
    assert np.median(t[cy - 10:cy + 10, cx - 10:cx + 10]) < 0.4 < np.median(t[40:140, 230:310])


def test_moved_camera_disables_the_empty_scene(fr):
    pl = scene.plate(fr[:20])
    assert scene.camera_shift(pl, fr[30])["usable"]
    f = fr[30]
    moved = type(f)(0, np.roll(f.y, 9, 1), f.u, f.v)
    assert not scene.camera_shift(pl, moved)["usable"]


def _row(**k):
    r = dict(index=0, face_px=60, confidence=0.7, sharpness=1.0, dark_share=0, bright_share=0, mean_luma=100, contrast=80, displacement_px=1, pose="profile",
             occluded=0.0, visible_parts=None)
    return r | k


def test_sharpness_alone_cannot_win():
    rows = [_row(index=1, sharpness=50, occluded=0.8), _row(index=2, sharpness=1), _row(index=3, sharpness=50, face_px=12)]
    r = quality.rank(rows, config.DEFAULTS["rank"])
    assert r[0]["index"] == 2 and r[-1]["too_small"]


def test_pose_preference_and_unknowns():
    rc = config.DEFAULTS["rank"] | {"prefer_pose": "frontal"}
    r = quality.rank([_row(index=1), _row(index=2, pose="frontal"), _row(index=3, pose="unknown", occluded=None, confidence=None)], rc)
    assert r[0]["index"] == 2
    assert next(q for q in r if q["index"] == 3)["unknown"] == ["visibility", "pose", "confidence"]


def test_pose_from_landmarks():
    f = np.array([[30, 40], [70, 40], [50, 60], [35, 80], [65, 80]], float)
    assert quality.pose_from_landmarks(f)[0] == "frontal"
    t = f.copy()
    t[2, 0] = 62
    assert quality.pose_from_landmarks(t)[0] == "three_quarter"
    s = f.copy()
    s[:, 0] = [48, 53, 70, 50, 54]
    assert quality.pose_from_landmarks(s)[0] == "profile" and quality.pose_from_landmarks(None)[0] == "unknown"


def test_blur_measure_orders_images(fr):
    import cv2
    y = fr[30].y
    assert quality.perceptual_blur(y) < quality.perceptual_blur(cv2.GaussianBlur(y, (0, 0), 2))


def _tex(seed, sigma=1.5, n=80):
    import cv2
    x = cv2.GaussianBlur(np.random.default_rng(seed).normal(0, 1, (n, n)).astype(np.float32), (0, 0), sigma)
    return np.repeat((0.5 + 0.12 * x / x.std())[..., None], 3, 2).clip(0, 1).astype(np.float32)


def test_multiframe_accepts_real_gain_and_improves_truth():
    t, rng = _tex(1), np.random.default_rng(2)
    c = {i: (t + rng.normal(0, 0.02, t.shape[:2])[..., None]).astype(np.float32) for i in range(7)}
    r = multiframe.fuse_checked(c, 3)
    assert r["accepted"], r["reason"]
    assert metrics.psnr(r["image"], t) > metrics.psnr(c[3], t) + 3


def test_multiframe_refuses_other_content_and_duplicates():
    r = multiframe.fuse_checked({i: _tex(i) for i in range(5)}, 2)
    assert not r["accepted"] and r["n_used"] == 1 and "rejected" in r["frames"][1]
    t = _tex(1)
    r = multiframe.fuse_checked({i: t.copy() for i in range(5)}, 2)
    assert not r["accepted"] and "duplicate" in r["frames"][1]


def test_fusion_ignores_a_moving_hand():
    t = _tex(1)
    o = t.copy()
    o[20:50, 20:50] = 0.95
    f, _ = multiframe.fuse(t, [o, t])
    assert np.abs(f - t).max() < 0.02


def test_metrics_basics():
    import cv2
    t = _tex(3)
    assert metrics.psnr(t, t) == 99 and metrics.ssim(t, t) == pytest.approx(1, abs=1e-4)
    up = np.clip(cv2.resize(t, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC), 0, 1)
    c = metrics.change(t, up, 4)
    assert c["consistency_ssim"] > 0.95 and c["geometry_shift"]["p95_px"] < 0.05 and c["fine_detail_ratio"] == pytest.approx(1, abs=0.01)
    moved = np.roll(up, 8, 1)  # 2 native pixels
    assert metrics.change(t, moved, 4)["geometry_shift"]["median_px"] == pytest.approx(2, abs=0.4)


def test_config_rejects_mistakes(tmp_path):
    for bad in ("fase: {detector: yunet}", "face: {detector: magic}", "select: {start: 9, end: 3}", "face: {roi: {x: 1}}", "color: {range: maybe}", "face: {annotations: missing.csv}"):
        (tmp_path / "c.yaml").write_text(bad)
        with pytest.raises(PipelineError):
            config.load(tmp_path / "c.yaml")
    assert config.load()["face"]["detector"] == "retinaface"


def test_lpips_when_installed():
    t, u = _tex(3), _tex(4)
    if metrics.lpips(t, t) is None:
        pytest.skip(metrics.lpips_problem())
    assert metrics.lpips(t, t) < 1e-4 < metrics.lpips(t, u)
