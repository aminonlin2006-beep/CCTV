import json, sys
from pathlib import Path
import cv2, numpy as np

D = Path(__file__).resolve().parents[1] / "tools" / "multiframe"
sys.path.insert(0, str(D))
import s2_align as A
import s3_nongen as N


def scene():
    r = np.random.default_rng(0)
    return cv2.normalize(cv2.GaussianBlur(r.normal(0, 1, (300, 320)).astype(np.float32), (0, 0), 3), None, 20, 200, cv2.NORM_MINMAX)


def test_ecc_recovers_known_motion_and_warp_direction():
    t = scene()
    M = cv2.getRotationMatrix2D((160, 150), 2.0, 1.0)
    M[:, 2] += (3.0, -2.0)
    moved = cv2.warpAffine(t, M, (320, 300), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    m = np.zeros((300, 320), np.uint8)
    m[60:240, 60:260] = 255
    c, E = A.ecc(t, moved, m)
    assert c > 0.99
    assert np.abs((E - M) @ [160, 150, 1]).max() < 0.1
    assert A.rms(A.warp(moved, E), t, m > 0) < 0.1 * A.rms(moved, t, m > 0)


def test_flow_is_limited():
    t = scene()
    _, f = A.flow_refine(t, np.roll(t, 6, 1), 1.5)
    assert np.abs(f).max() <= 1.5


def test_classical_methods_keep_shape_range_and_input():
    y = scene()[:104, :104]
    before = y.copy()
    for k, f in N.methods(np.linspace(0, np.pi, 5), np.linspace(1, 0.3, 5)).items():
        o = f(y)
        assert o.shape == y.shape and np.isfinite(o).all(), k
    assert np.array_equal(y, before)


def test_windows_are_consistent():
    W = json.loads((D / "windows.json").read_text())
    for n in "MLP":
        w = W[n]
        assert w["range"][0] <= w["ref"] <= w["range"][1]
        for x0, y0, x1, y1, v in w["roi"].values():
            assert 880 <= x0 < x1 <= 1200 and 660 <= y0 < y1 <= 960 and v in ("open", "partial", "occluded")
