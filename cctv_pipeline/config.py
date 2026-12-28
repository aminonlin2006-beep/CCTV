"""Defaults + YAML overrides. Unknown keys are errors, so a typo cannot be ignored silently."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

from .util import PipelineError

DEFAULTS = {
    # frame indices are 0-based decode-order positions in the input file; end is inclusive
    "select": {"start": 0, "end": None, "scan_step": 5, "max_window": 60, "frames": None},
    "color": {"range": "auto", "matrix": "auto"},
    # detector: yunet | scrfd | retinaface | none ; roi: {frame, x, y, w, h} overrides the detector
    "face": {"detector": "retinaface", "min_score": 0.5, "upscale": 1, "roi": None, "parsing": False, "annotations": None},
    # empty: [first, last] person-free frames (same camera view); empty_input: another file holding them
    "scene": {"empty": None, "empty_input": None, "wall": None, "white": 1.35, "gamma": 0.42},
    "rank": {
        "top": 5, "min_face_px": 24, "prefer_pose": None,
        "weights": {"visibility": 3.0, "size": 2.0, "exposure": 1.0, "contrast": 1.0, "sharpness": 1.0, "motion": 1.0, "confidence": 1.5, "pose": 1.0},
    },
    "render": {"scale": 4, "context": 1.6},
    "models": {"enhance": [], "generative": [], "codeformer_w": 1.0},
    "multiframe": {"enabled": True, "min_zncc": 0.9, "max_frames": 9},
    "runtime": {"device": "auto", "half": True, "batch": 4, "tile": 512, "threads": 0},
}
FREE = {"face.roi", "scene.wall", "scene.empty"}


def _merge(base, over, path=""):
    for k, v in (over or {}).items():
        p = f"{path}{k}"
        if k not in base:
            raise PipelineError(f"unknown config key: {p}")
        if isinstance(base[k], dict) and p not in FREE:
            if not isinstance(v, dict):
                raise PipelineError(f"config key {p} must be a mapping")
            _merge(base[k], v, p + ".")
        else:
            base[k] = v
    return base


def load(path=None, overrides=None) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        if not Path(path).is_file():
            raise PipelineError(f"config file not found: {path}")
        _merge(cfg, yaml.safe_load(Path(path).read_text(encoding="utf-8")))
    _merge(cfg, overrides)
    s = cfg["select"]
    if s["scan_step"] < 1 or s["max_window"] < 1:
        raise PipelineError("select.scan_step and select.max_window must be >= 1")
    if s["end"] is not None and s["end"] < s["start"]:
        raise PipelineError("select.end is before select.start")
    if cfg["color"]["range"] not in ("auto", "full", "limited") or cfg["color"]["matrix"] not in ("auto", "bt601", "bt709"):
        raise PipelineError("color.range must be auto|full|limited and color.matrix auto|bt601|bt709")
    if cfg["face"]["detector"] not in ("yunet", "scrfd", "retinaface", "none"):
        raise PipelineError("face.detector must be yunet|scrfd|retinaface|none")
    for key, f in (("face.annotations", cfg["face"]["annotations"]), ("scene.empty_input", cfg["scene"]["empty_input"])):
        if f and not Path(f).is_file():
            raise PipelineError(f"{key}: file not found: {f} (paths are relative to the current folder)")
    r = cfg["face"]["roi"]
    if r is not None and (not isinstance(r, dict) or set(r) != {"frame", "x", "y", "w", "h"}):
        raise PipelineError("face.roi needs exactly: frame, x, y, w, h")
    return cfg
