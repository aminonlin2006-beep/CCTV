"""End to end on the synthetic clip, output separation, provenance, model runtime."""
import json
import shutil

import cv2
import numpy as np
import pytest
from conftest import head_center

from cctv_pipeline import cli, config, detect, models, registry, runner
from cctv_pipeline.util import PipelineError, sha256_file

cx, cy = head_center(30)
CFG = {"face": {"detector": "none", "roi": {"frame": 30, "x": int(cx - 20), "y": int(cy - 20), "w": 40, "h": 40}},
       "scene": {"empty": [0, 19], "wall": [[[10, 10], [310, 10], [310, 180], [10, 180]]]}, "select": {"start": 0}, "runtime": {"device": "cpu"}}


class Fake:
    """Stands in for a network so that saving, labels and metadata can be tested without weights."""

    def __init__(self, name, runtime, w):
        self.spec, self.name, self.stats = registry.spec(name), name, {"device": "cpu", "dtype": "x", "peak_vram_mb": None, "seconds": 0.0}
        self.face, self.scale = self.spec["family"] == "generative_face", 1 if self.spec["family"] != "super_resolution" else 4

    def __call__(self, xs):
        return [cv2.resize(x, None, fx=self.scale, fy=self.scale) for x in xs]


def test_full_run_separates_and_documents(clip, tmp_path, monkeypatch):
    monkeypatch.setattr(models, "Restorer", Fake)
    monkeypatch.setattr(registry, "checksum", lambda n: "0" * 64)
    cfg = config.load(None, CFG | {"models": {"enhance": ["SCUNet_psnr", "SwinIR_psnr_x4"], "generative": ["GFPGANv1.4"]}})
    before = sha256_file(clip)
    m = runner.run_one(clip, tmp_path / "o", cfg, log=lambda *_: None)
    o = tmp_path / "o"
    assert m["status"] == "ok" and not m["skipped"] and sha256_file(clip) == before == m["source_sha256"]
    for r in m["outputs"]:
        p = o / r["file"]
        assert sha256_file(p) == r["output_sha256"] and json.loads(p.with_suffix(".json").read_text())["label"] == r["label"]
        assert p.parts[len(o.parts)] == {"B": "B_non_generative_enhancement", "C": "C_generative_restoration"}[r["group"]]
        assert (r["label"] == "MODEL-ESTIMATED") == ("model" in r)
    gen = [r for r in m["outputs"] if r.get("model") == "GFPGANv1.4"]
    assert gen and all(r["group"] == "C" and "NOT aligned" in r["alignment"] for r in gen)
    assert cv2.imread(str(o / gen[0]["file"])).shape[0] == 512 + 26  # label strip below the picture, not over it
    assert len(list((o / "A_original_evidence/frames_png").iterdir())) == cfg["rank"]["top"]
    assert "AI-GENERATED" in (o / "REPORT.md").read_text(encoding="utf-8")
    with pytest.raises(PipelineError, match="refusing to overwrite"):
        runner.run_one(clip, o, cfg, log=lambda *_: None)


def test_missing_weights_are_reported_not_hidden(clip, tmp_path, monkeypatch):
    monkeypatch.setenv("CCTV_WEIGHTS", str(tmp_path / "none"))
    m = runner.run_one(clip, tmp_path / "o", config.load(None, CFG | {"models": {"enhance": ["SwinIR_psnr_x4"]}}), log=lambda *_: None)
    assert m["status"] == "ok" and len(m["skipped"]) == 1 and "SwinIR_psnr_x4" in m["skipped"][0]["stage"]


def test_batch_folder_survives_a_bad_file(clip, tmp_path):
    d = tmp_path / "in"
    d.mkdir()
    shutil.copy(clip, d / "good.mkv")
    (d / "bad.mp4").write_bytes(b"x")
    r = runner.run_many(d, tmp_path / "o", config.load(None, CFG), log=lambda *_: None)
    assert r["good.mkv"] == "ok" and r["bad.mp4"].startswith("FAILED") and (tmp_path / "o/batch.json").is_file()


def test_cli(clip, tmp_path, capsys):
    assert cli.main(["probe", str(clip)]) == 0 and json.loads(capsys.readouterr().out)["codec"] == "hevc"
    assert cli.main(["extract", str(clip), "--out", str(tmp_path / "x"), "--frames", "3-9:3,20"]) == 0
    assert cli.parse_frames("3-9:3,20") == [3, 6, 9, 20]
    assert cli.main(["extract", str(clip), "--out", str(tmp_path / "x"), "--frames", "1"]) == 2
    assert cli.main(["run", str(clip), "--out", str(tmp_path / "y"), "--roi", "1,2"]) == 2


def test_corrupt_weights_are_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("CCTV_WEIGHTS", str(tmp_path))
    (tmp_path / "det_10g.onnx").write_bytes(b"tampered")
    with pytest.raises(PipelineError, match="checksum mismatch"):
        registry.locate("scrfd")


def test_out_of_memory_halves_the_batch():
    pytest.importorskip("torch")
    seen = []

    def fn(xs):
        seen.append(len(xs))
        if len(xs) > 2:
            raise RuntimeError("CUDA out of memory")
        return xs
    assert models.batched(fn, list(range(7)), 8) == list(range(7)) and seen[:3] == [7, 4, 2]
    with pytest.raises(RuntimeError, match="shape"):
        models.batched(lambda x: (_ for _ in ()).throw(RuntimeError("shape")), [1], 4)


def test_tiling_has_no_seams():
    x = np.random.default_rng(0).random((90, 130, 3), np.float32)
    f = lambda xs: [np.kron(cv2.GaussianBlur(q, (0, 0), 2), np.ones((2, 2, 1), np.float32)) for q in xs]
    assert np.abs(models.tiled(f, x, 2, 40)[4:-4, 4:-4] - f([x])[0][4:-4, 4:-4]).max() < 1e-3


def test_generative_models_are_never_group_b():
    assert all(m["group"] == "C" for m in registry.MODELS.values() if m["family"] == "generative_face")
    assert config.DEFAULTS["models"]["generative"] == []


def _have(n):
    try:
        registry.locate(n)
        return True
    except PipelineError:
        return False


@pytest.mark.parametrize("name", ["SCUNet_psnr", "SwinIR_psnr_x4", "FBCNN", "NAFNet_GoPro", "RealESRGAN_x4plus", "GFPGANv1.4", "CodeFormer", "RestoreFormer"])
def test_real_weights_run(name):
    if not _have(name):
        pytest.skip("weights not installed")
    R = models.Restorer(name, config.DEFAULTS["runtime"] | {"device": "cpu"})
    n = 512 if R.face else 64
    x = cv2.GaussianBlur(np.random.default_rng(0).random((n, n, 3), np.float32), (0, 0), 3)
    o = R([x])[0]
    assert o.shape == (n * R.scale, n * R.scale, 3) and 0 <= o.min() and o.max() <= 1


def test_nafnet_layout_is_supported():
    pytest.importorskip("spandrel")
    models._torch()
    from spandrel.architectures.NAFNet import NAFNetArch
    from spandrel.architectures.NAFNet.__arch.NAFNet_arch import NAFNet
    n = NAFNet(img_channel=3, width=8, middle_blk_num=1, enc_blk_nums=[1, 1, 1, 2], dec_blk_nums=[1, 1, 1, 1])
    assert NAFNetArch().load(n.state_dict()).scale == 1


@pytest.mark.parametrize("name", ["yunet", "scrfd", "retinaface"])
def test_detectors_load_and_stay_silent_on_a_wall(name):
    if not _have(name):
        pytest.skip("weights not installed")
    assert detect.DETECTORS[name](0.5).detect(np.full((160, 160, 3), 0.5, np.float32)) == []
