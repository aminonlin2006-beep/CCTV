"""Face detectors behind one interface: detect(rgb float) -> [{box:(x,y,w,h), score, landmarks 5x2}]. Detection only, never recognition."""
from __future__ import annotations

import cv2
import numpy as np

from . import registry
from .util import PipelineError


def _u8bgr(rgb):
    return (np.clip(rgb, 0, 1)[..., ::-1] * 255).round().astype(np.uint8)


class YuNet:
    name = "yunet"

    def __init__(self, min_score=0.5, device="cpu"):
        self.d = cv2.FaceDetectorYN.create(str(registry.locate("yunet")), "", (320, 320), min_score, 0.3, 500)

    def detect(self, rgb):
        im = _u8bgr(rgb)
        self.d.setInputSize((im.shape[1], im.shape[0]))
        _, r = self.d.detect(im)
        return [] if r is None else [dict(box=tuple(map(float, q[:4])), score=float(q[14]), landmarks=q[4:14].reshape(5, 2).astype(float)) for q in r]


class SCRFD:
    name = "scrfd"

    def __init__(self, min_score=0.5, device="cpu"):
        try:
            import onnxruntime as ort
        except ImportError as e:
            raise PipelineError("SCRFD needs onnxruntime: pip install onnxruntime (or onnxruntime-gpu)") from e
        want = ["CUDAExecutionProvider"] if device == "cuda" else []
        ort.set_default_logger_severity(3)  # the exported file declares a fixed output shape and warns on every other size
        self.s = ort.InferenceSession(str(registry.locate("scrfd")), providers=[p for p in want if p in ort.get_available_providers()] + ["CPUExecutionProvider"])
        self.t = min_score

    def detect(self, rgb):
        im = _u8bgr(rgb)
        h, w = im.shape[:2]
        H, W = -(-h // 32) * 32, -(-w // 32) * 32
        x = np.zeros((H, W, 3), np.float32)
        x[:h, :w] = im[..., ::-1]
        o = self.s.run(None, {self.s.get_inputs()[0].name: ((x - 127.5) / 128).transpose(2, 0, 1)[None]})
        B, S, K = [], [], []
        for i, st in enumerate((8, 16, 32)):
            sc, bb, kp = (o[i + 3 * j].reshape(-1, n) for j, n in ((0, 1), (1, 4), (2, 10)))
            yy, xx = np.mgrid[:H // st, :W // st]
            c = np.repeat(np.stack([xx, yy], -1).reshape(-1, 2) * st, 2, 0).astype(np.float32)
            k = sc[:, 0] >= self.t
            c, bb, kp = c[k], bb[k] * st, kp[k] * st
            B.append(np.hstack([c - bb[:, :2], bb[:, :2] + bb[:, 2:]]))
            S.append(sc[k, 0])
            K.append(kp.reshape(-1, 5, 2) + c[:, None])
        B, S, K = map(np.concatenate, (B, S, K))
        keep = np.array(cv2.dnn.NMSBoxes(B.tolist(), S.tolist(), self.t, 0.4)).ravel() if len(B) else []
        return [dict(box=tuple(map(float, B[i])), score=float(S[i]), landmarks=K[i].astype(float)) for i in keep]


class RetinaFace:
    name = "retinaface"

    def __init__(self, min_score=0.5, device="cpu"):
        try:
            import torch
            from facexlib.detection.retinaface import RetinaFace as Net
        except ImportError as e:
            raise PipelineError("RetinaFace needs torch and facexlib: pip install --no-deps facexlib") from e
        sd = registry.load_state("retinaface")
        import torchvision
        real = torchvision.models.resnet50  # facexlib asks for ImageNet weights that are overwritten right after
        try:
            torchvision.models.resnet50 = lambda *a, **k: real(weights=None)
            self.n = Net(network_name="resnet50", device=device)
        finally:
            torchvision.models.resnet50 = real
        self.n.load_state_dict({k.removeprefix("module."): v for k, v in sd.items()})
        self.n.eval().to(device)
        self.t, self.torch = min_score, torch

    def detect(self, rgb):
        with self.torch.no_grad():
            r = self.n.detect_faces(_u8bgr(rgb), self.t)
        return [dict(box=(float(q[0]), float(q[1]), float(q[2] - q[0]), float(q[3] - q[1])), score=float(q[4]), landmarks=np.asarray(q[5:15], float).reshape(5, 2)) for q in r]


DETECTORS = {"yunet": YuNet, "scrfd": SCRFD, "retinaface": RetinaFace}


def scaled(det, rgb, up=1, offset=(0, 0)):
    """Detect on an enlarged copy (small CCTV faces) and return coordinates in native frame pixels."""
    im = rgb if up == 1 else cv2.resize(rgb, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
    o = np.array(offset, float)
    return [dict(box=(d["box"][0] / up + o[0], d["box"][1] / up + o[1], d["box"][2] / up, d["box"][3] / up), score=d["score"], landmarks=d["landmarks"] / up + o)
            for d in det.detect(im)]


class Parser:
    """BiSeNet face parsing: which parts are visible. Used only as an occlusion hint."""
    PARTS = {"brow": (2, 3), "eye": (4, 5), "ear": (7, 8), "nose": (10,), "mouth": (11, 12, 13), "skin": (1,)}

    def __init__(self, device="cpu"):
        try:
            import torch
            from facexlib.parsing.bisenet import BiSeNet
        except ImportError as e:
            raise PipelineError("face.parsing needs torch and facexlib") from e
        self.torch, self.device, self.n = torch, device, BiSeNet(num_class=19)
        self.n.load_state_dict(registry.load_state("bisenet"))
        self.n.eval().to(device)

    def visible(self, rgb_head) -> dict | None:
        """None when no face region was recognised at all: then the parser knows nothing about occlusion."""
        x = cv2.resize(rgb_head, (512, 512), interpolation=cv2.INTER_CUBIC)
        x = (x - np.float32([0.485, 0.456, 0.406])) / np.float32([0.229, 0.224, 0.225])
        with self.torch.no_grad():
            m = self.n(self.torch.from_numpy(x.transpose(2, 0, 1)[None]).to(self.device))[0].argmax(1)[0].cpu().numpy()
        r = {k: float(np.isin(m, v).mean()) for k, v in self.PARTS.items()}
        return r if r["skin"] > 0.03 else None
