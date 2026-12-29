"""Every model the pipeline can use: source, checksum, licence, evidence group. Files are verified before loading."""
from __future__ import annotations

import os
import urllib.request
import zipfile
from pathlib import Path

from .util import PipelineError, sha256_file

GH = "https://github.com/"
# family : denoise (1) | super_resolution (2) | generative_face (3) | detector | parsing
# group  : B = non-generative, C = generative -> own folder and an AI-GENERATED label
MODELS = {
    "FBCNN": dict(file="fbcnn_color.pth", family="denoise", group="B", url=GH + "jiaxi-jiang/FBCNN/releases/download/v1.0/fbcnn_color.pth",
                  sha256="8b0e4ef23d59cf7ac934a342cb31a17619e4fa4a0b3374a9d78c5174312387e8", license="Apache-2.0"),
    "SCUNet_psnr": dict(file="scunet_psnr.pth", family="denoise", group="B", url=GH + "cszn/KAIR/releases/download/v1.0/scunet_color_real_psnr.pth",
                        sha256="fa78899ba2caec9d235a900e91d96c689da71c42029230c2028b00f09f809c2e", license="Apache-2.0"),
    "NAFNet_GoPro": dict(file="NAFNet-GoPro-width64.pth", family="denoise", group="B", url="https://huggingface.co/nyanko7/nafnet-models/resolve/main/NAFNet-GoPro-width64.pth",
                         sha256="329d3ab4077b8d6b7ff61de376e483714667960bf85be027bf4335cda701196f", license="MIT"),
    "SwinIR_psnr_x4": dict(file="SwinIR_realx4_psnr.pth", family="super_resolution", group="B",
                           url=GH + "JingyunLiang/SwinIR/releases/download/v0.0/003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_PSNR.pth",
                           sha256="1fd8fed99684bd271db55563e4906d36459cf535446820053f7a1081d4781dc5", license="Apache-2.0"),
    "RealESRGAN_x4plus": dict(file="RealESRGAN_x4plus.pth", family="super_resolution", group="C",
                              url=GH + "xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
                              sha256="4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1", license="BSD-3-Clause"),
    "GFPGANv1.4": dict(file="GFPGANv1.4.pth", family="generative_face", group="C", url=GH + "TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth",
                       sha256="e2cd4703ab14f4d01fd1383a8a8b266f9a5833dacee8e6a79d3bf21a1b6be5ad", license="Apache-2.0 (see upstream third-party notes)"),
    "CodeFormer": dict(file="codeformer.pth", family="generative_face", group="C", url=GH + "sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth",
                       sha256="1009e537e0c2a07d4cabce6355f53cb66767cd4b4297ec7a4a64ca4b8a5684b7", license="S-Lab License 1.0 (non-commercial)"),
    "RestoreFormer": dict(file="RestoreFormer.ckpt", family="generative_face", group="C",
                          url=GH + "wzhouxiff/RestoreFormerPlusPlus/releases/download/v1.0.0/RestoreFormer.ckpt",
                          sha256="4a193c716bc27cc0533d1b9307100c671e7b584ffa3ba6648182fea4b3228dff", license="Apache-2.0"),
    "yunet": dict(file="face_detection_yunet_2023mar.onnx", family="detector",
                  url="https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
                  sha256="8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4", license="MIT"),
    "scrfd": dict(file="det_10g.onnx", family="detector", url=GH + "deepinsight/insightface/releases/download/v0.7/buffalo_l.zip", member="det_10g.onnx", sha256="5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91",
                  license="InsightFace models: non-commercial research only",
                  note="Only the detector is taken from the archive; its face-recognition models are never extracted or used."),
    "retinaface": dict(file="retinaface_r50.pth", family="detector", url=GH + "xinntao/facexlib/releases/download/v0.1.0/detection_Resnet50_Final.pth",
                       sha256="6d1de9c2944f2ccddca5f5e010ea5ae64a39845a86311af6fdf30841b0a5a16d", license="MIT"),
    "bisenet": dict(file="parsing_bisenet.pth", family="parsing", url=GH + "xinntao/facexlib/releases/download/v0.2.0/parsing_bisenet.pth",
                    sha256="468e13ca13a9b43cc0881a9f99083a430e9c0a38abd935431d1c28ee94b26567", license="MIT"),
}
_checked: dict[Path, str] = {}


def weights_dir() -> Path:
    return Path(os.environ.get("CCTV_WEIGHTS", Path.home() / "weights"))


def spec(name) -> dict:
    if name not in MODELS:
        raise PipelineError(f"unknown model '{name}'. Known: {', '.join(MODELS)}")
    return MODELS[name]


def locate(name) -> Path:
    """Path of a verified weight file, or a clear error."""
    m = spec(name)
    p = weights_dir() / m["file"]
    if not p.is_file():
        raise PipelineError(f"weights for {name} are missing: {p}. " + (m.get("note") or f"Run: python -m cctv_pipeline fetch-weights {name}"))
    if p not in _checked:
        _checked[p] = sha256_file(p)
        if m["sha256"] and _checked[p] != m["sha256"]:
            raise PipelineError(f"checksum mismatch for {p}; delete it and download again")
    return p


def checksum(name) -> str:
    return _checked[locate(name)]


def load_state(name):
    """torch.load without arbitrary unpickling. Pre-1.6 files need the old loader: allowed only when a pinned checksum has just matched."""
    import pickle

    import torch
    p = locate(name)
    try:
        return torch.load(p, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError as e:
        if not spec(name)["sha256"]:
            raise PipelineError(f"{p.name} needs the unsafe loader and has no pinned checksum; refusing to open it") from e
        return torch.load(p, map_location="cpu", weights_only=False)


def fetch(names) -> list[str]:
    done = []
    weights_dir().mkdir(parents=True, exist_ok=True)
    for n in names:
        m, p = spec(n), weights_dir() / spec(n)["file"]
        if p.is_file():
            locate(n)
            done.append(f"{n}: already present, checksum ok")
            continue
        if not m["url"]:
            done.append(f"{n}: MANUAL download needed. {m['note']}")
            continue
        tmp = p.with_suffix(p.suffix + ".part")
        try:
            urllib.request.urlretrieve(m["url"], tmp)
        except OSError as e:
            tmp.unlink(missing_ok=True)
            raise PipelineError(f"download of {n} failed: {e}") from e
        if m.get("member"):
            arc = tmp.with_suffix(".zip")
            tmp.rename(arc)
            with zipfile.ZipFile(arc) as z:
                tmp.write_bytes(z.read(m["member"]))
            arc.unlink()
        if m["sha256"] and sha256_file(tmp) != m["sha256"]:
            tmp.unlink()
            raise PipelineError(f"downloaded file for {n} has a wrong checksum and was discarded")
        tmp.rename(p)
        done.append(f"{n}: downloaded, checksum ok")
    return done
