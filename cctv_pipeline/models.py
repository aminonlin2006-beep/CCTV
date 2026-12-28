"""Loads restoration models and runs them on CPU or GPU with batching, half precision and out-of-memory recovery."""
from __future__ import annotations

import functools
import time

import cv2
import numpy as np

from . import registry
from .util import PipelineError

# FFHQ 512 template used by the face-prior models (left eye, right eye, nose, mouth corners; image order)
FFHQ = np.float32([[192.98, 239.95], [318.90, 240.19], [256.63, 314.02], [201.26, 371.41], [313.09, 371.15]])


def _torch():
    try:
        import torch
    except ImportError as e:
        raise PipelineError("models need PyTorch: pip install -e '.[models]'") from e
    if not hasattr(torch.jit, "script"):  # removed in recent releases; spandrel's CodeFormer still references it
        torch.jit.script = lambda f, *a, **k: f
    return torch


def pick_device(want="auto"):
    torch = _torch()
    if want == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if want == "cuda" and not torch.cuda.is_available():
        raise PipelineError("device=cuda requested, but PyTorch sees no CUDA GPU (check the driver and the torch build)")
    return want


@functools.lru_cache(maxsize=2)
def _load(name, device):
    torch = _torch()
    try:
        import spandrel
        import spandrel_extra_arches
    except ImportError as e:
        raise PipelineError("models need spandrel and spandrel_extra_arches: pip install -e '.[models]'") from e
    spandrel_extra_arches.install(ignore_duplicates=True)
    sd = registry.load_state(name)
    if name == "RestoreFormer":
        sd = {k[6:]: v for k, v in sd["state_dict"].items() if k.startswith("vqvae.") and "utility_counter" not in k}
    return spandrel.ModelLoader(device=device).load_from_state_dict(sd).eval()


def is_oom(e):
    return type(e).__name__ == "OutOfMemoryError" or "out of memory" in str(e).lower()


def batched(fn, items, batch):
    """fn(list) -> list. Halves the batch when memory runs out; re-raises only if one single item does not fit."""
    out, i = [], 0
    while i < len(items):
        try:
            out += fn(items[i:i + batch])
            i += batch
        except RuntimeError as e:
            if not is_oom(e) or batch == 1:
                raise
            torch = _torch()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            batch = max(1, batch // 2)
    return out


def tiled(fn, x, scale, tile, pad=32):
    """Overlapping tiles for one image that does not fit in memory."""
    h, w = x.shape[:2]
    out = np.zeros((h * scale, w * scale, 3), np.float32)
    for y in range(0, h, tile):
        for z in range(0, w, tile):
            y0, z0, y1, z1 = max(0, y - pad), max(0, z - pad), min(h, y + tile + pad), min(w, z + tile + pad)
            o, ye, ze = fn([x[y0:y1, z0:z1]])[0], min(h, y + tile), min(w, z + tile)
            out[y * scale:ye * scale, z * scale:ze * scale] = o[(y - y0) * scale:(ye - y0) * scale, (z - z0) * scale:(ze - z0) * scale]
    return out


class Restorer:
    def __init__(self, name, runtime, codeformer_w=1.0):
        self.name, self.spec, self.rt, self.w = name, registry.spec(name), runtime, codeformer_w
        if self.spec["family"] in ("detector", "parsing"):
            raise PipelineError(f"{name} is not a restoration model")
        torch = _torch()
        if runtime["threads"]:
            torch.set_num_threads(runtime["threads"])
        self.device = pick_device(runtime["device"])
        self.m = _load(name, self.device)
        self.dtype = torch.float32
        if self.device == "cuda" and runtime["half"]:
            self.dtype = torch.float16 if self.m.supports_half else torch.bfloat16 if self.m.supports_bfloat16 else torch.float32
        self.m.to(device=self.device, dtype=self.dtype)
        self.face, self.scale = self.spec["family"] == "generative_face", self.m.scale
        self.stats = {"device": self.device, "dtype": str(self.dtype), "seconds": 0.0, "images": 0, "peak_vram_mb": None}

    def _fwd(self, xs):
        torch = _torch()
        t = torch.from_numpy(np.ascontiguousarray(np.stack([x.transpose(2, 0, 1) for x in xs]))).to(self.device, self.dtype)
        with torch.inference_mode():
            if self.name == "CodeFormer":
                o = self.m.model(t * 2 - 1, weight=self.w)
                o = (o[0] if isinstance(o, (tuple, list)) else o) / 2 + 0.5
            else:
                o = self.m(t)
        o = o.float().clamp(0, 1).cpu().numpy().transpose(0, 2, 3, 1)
        if not np.isfinite(o).all():
            raise PipelineError(f"{self.name} returned invalid numbers with {self.dtype}; set runtime.half: false")
        return list(o)

    def __call__(self, images):
        """images: equally sized float RGB arrays at native scale."""
        torch = _torch()
        h, w = images[0].shape[:2]
        k = 1 if self.face else 64
        p = [np.pad(x, ((0, -h % k), (0, -w % k), (0, 0)), "reflect" if min(h, w) > 64 else "symmetric").astype(np.float32) for x in images]
        if self.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        try:
            o = batched(self._fwd, p, self.rt["batch"])
        except RuntimeError as e:
            if not is_oom(e) or self.face:
                raise PipelineError(f"{self.name} failed on {self.device}: {e}") from e
            torch.cuda.empty_cache()
            o = [tiled(self._fwd, x, self.scale, self.rt["tile"]) for x in p]
        self.stats["seconds"] += time.time() - t0
        self.stats["images"] += len(images)
        if self.device == "cuda":
            self.stats["peak_vram_mb"] = round(max(self.stats["peak_vram_mb"] or 0, torch.cuda.max_memory_allocated() / 2**20))
        return [q[:h * self.scale, :w * self.scale] for q in o]


def face_input(crop, landmarks=None):
    """512x512 input for a face-prior model. With 5 landmarks (crop pixels) it is aligned to FFHQ, otherwise the crop is only enlarged.
    Returns (image, how, zoom)."""
    if landmarks is not None:
        M, _ = cv2.estimateAffinePartial2D(np.float32(landmarks), FFHQ, method=cv2.LMEDS)
        if M is not None:
            return np.clip(cv2.warpAffine(crop, M, (512, 512), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), 0, 1), "ffhq-aligned", float(np.sqrt(abs(np.linalg.det(M[:, :2]))))
    h, w = crop.shape[:2]
    s = min(h, w)
    y, x = (h - s) // 2, (w - s) // 2
    return np.clip(cv2.resize(crop[y:y + s, x:x + s], (512, 512), interpolation=cv2.INTER_CUBIC), 0, 1), "centre-crop, NOT aligned", 512 / s
