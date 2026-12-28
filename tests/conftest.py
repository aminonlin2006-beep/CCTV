import subprocess

import cv2
import numpy as np
import pytest

W, H, N = 320, 192, 40


def head_center(n):
    return 110 + 1.7 * n, 90 + 0.6 * n


def _scene(n, person=True):
    """Blue-lit block wall; a textured disc (the 'head') moves with a known sub-pixel path."""
    rng = np.random.default_rng(5)
    S = 4
    im = np.full((H * S, W * S, 3), 150, np.float32)
    im += cv2.GaussianBlur(rng.normal(0, 60, im.shape[:2]).astype(np.float32), (0, 0), 6)[..., None]
    for y in range(0, H, 48):
        cv2.line(im, (0, y * S), (W * S, y * S), (60, 60, 60), 6)
        for x in range((y // 48 % 2) * 40, W, 80):
            cv2.line(im, (x * S, y * S), (x * S, (y + 48) * S), (60, 60, 60), 6)
    if person:
        cx, cy = head_center(n)
        t = cv2.GaussianBlur(np.random.default_rng(9).normal(0, 1, (240, 240)).astype(np.float32), (0, 0), 7)
        t = np.dstack([110 + 900 * t] * 3) * np.float32([1.0, 0.85, 0.75])
        M = np.float32([[1, 0, (cx + 0.5) * S - 120], [0, 1, (cy + 0.5) * S - 120]])
        m = np.zeros((240, 240), np.float32)
        cv2.circle(m, (120, 120), 88, 1, -1)
        a = cv2.warpAffine(m, M, (W * S, H * S))[..., None]
        im = im * (1 - a) + cv2.warpAffine(t, M, (W * S, H * S)) * a
    im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA) * np.float32([0.45, 0.75, 1.15])  # RGB cast
    return np.clip(im, 0, 255).astype(np.uint8)


def encode(path, frames, extra=(), codec="libx265"):
    p = subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "25", "-i", "-", *extra,
                        "-c:v", codec, *(["-x265-params", "log-level=none:keyint=20:min-keyint=20:scenecut=0:bframes=0", "-crf", "18"] if codec == "libx265" else []),
                        "-pix_fmt", "yuv420p", str(path)], input=b"".join(f.tobytes() for f in frames), capture_output=True)
    if p.returncode:
        pytest.skip("this ffmpeg cannot encode the synthetic clip: " + p.stderr.decode()[-200:])
    return path


@pytest.fixture(scope="session")
def clip(tmp_path_factory):
    """20 empty frames, then 20 with the moving head."""
    return encode(tmp_path_factory.mktemp("v") / "synthetic.mkv", [_scene(n, n >= 20) for n in range(N)])


@pytest.fixture(scope="session")
def vfr_clip(tmp_path_factory):
    return encode(tmp_path_factory.mktemp("v") / "vfr.mkv", [_scene(n) for n in range(20)], ["-vf", "select='not(between(n,5,9))'", "-fps_mode", "passthrough"])


@pytest.fixture(scope="session")
def probed(clip):
    from cctv_pipeline.probe import probe
    return probe(clip)
