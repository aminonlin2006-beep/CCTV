"""One command from recording to separated, traceable results."""
from __future__ import annotations

import csv
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from . import __version__, artifacts, detect, metrics, models, multiframe, quality, registry, scene, track
from .frames import decide_color, extract, frame_id, read, save_png, to_rgb
from .probe import probe
from .util import PipelineError, environment, new_run_dir, sha256_file, write_json

DIRS = {"A": "A_original_evidence", "B": "B_non_generative_enhancement", "C": "C_generative_restoration"}
VIDEO = {".dav", ".mkv", ".mp4", ".avi", ".h265", ".hevc", ".mov", ".ts"}


class Run:
    def __init__(self, src, out, cfg, log=print):
        self.src, self.cfg, self.log, self.t0 = Path(src), cfg, log, time.time()
        self.out = new_run_dir(out)
        for d in [*DIRS.values(), "reports"]:
            (self.out / d).mkdir()
        self.records, self.skipped, self.stage_s = [], [], {}

    def stage(self, name, fn, optional=False):
        t = time.time()
        self.log(f"[{time.time() - self.t0:6.1f}s] {name}")
        try:
            return fn()
        except PipelineError as e:
            if not optional:
                raise
            self.skipped.append({"stage": name, "reason": str(e)})
            self.log(f"          skipped: {e}")
        finally:
            self.stage_s[name] = round(time.time() - t, 2)

    # ---------------------------------------------------------------- output with provenance
    def save(self, group, rel, img, label, native=None, scale=1, zoom=1.0, **meta):
        path = self.out / DIRS[group] / rel
        text = "AI-GENERATED (generative restoration) - NOT EVIDENCE" if group == "C" else None
        save_png(path, img, text)
        rec = {"file": str(path.relative_to(self.out)), "group": group, "label": label, "output_sha256": sha256_file(path), "scale": scale, "input_enlarged": round(zoom, 3), **meta}
        if native is not None:
            rec["change_vs_input"] = metrics.change(native, img, scale, self.cfg.get("_lpips", False), zoom)
        write_json(path.with_suffix(".json"), rec)
        self.records.append(rec)

    # ---------------------------------------------------------------- stages
    def execute(self):
        c = self.cfg
        self.info, self.rows = self.stage("probe", lambda: probe(self.src))
        i, n = self.info, len(self.rows)
        write_json(self.out / "reports/probe.json", i)
        w, h = i["width"], i["height"]
        start, end = c["select"]["start"] or 0, n - 1 if c["select"]["end"] is None else min(c["select"]["end"], n - 1)
        if start >= n:
            raise PipelineError(f"select.start={start}, but the file has only {n} frames")
        step = max(1, (end - start) // 24)
        sample = list(read(self.src, w, h, start, end, step))
        self.color = decide_color(i, sample, c["color"])
        write_json(self.out / "reports/color.json", self.color)
        q = start + (end - start) // 2 - min(25, (end - start) // 2)
        write_json(self.out / "reports/compression.json", self.stage("compression artefacts", lambda: artifacts.analyse(read(self.src, w, h, q, min(end, q + 50)), self.rows, i)))
        del sample
        det = None
        if c["face"]["detector"] != "none":
            det = self.stage("face detector", lambda: detect.DETECTORS[c["face"]["detector"]](c["face"]["min_score"], self._dev()), optional=c["face"]["roi"] is not None)
        seeds = self._seeds(det, start, end)
        if not seeds:
            self.log("no face found: only the evidence and measurements are written. Set face.roi to work on a head you can see.")
            wanted = c["select"]["frames"] or [start]
            self.table = self.stage("extract evidence", lambda: extract(self.src, i, self.rows, self.color, self.out / DIRS["A"], wanted))
            return self.finish("no_face")
        self._windows(seeds, det, start, end)
        return self.finish("ok")

    def _dev(self):
        if self.cfg["runtime"]["device"] == "cpu":
            return "cpu"
        try:
            return models.pick_device(self.cfg["runtime"]["device"])
        except PipelineError:
            if self.cfg["runtime"]["device"] == "cuda":
                raise
            return "cpu"

    def _seeds(self, det, start, end):
        r = self.cfg["face"]["roi"]
        if r:
            if not start <= r["frame"] <= end:
                raise PipelineError("face.roi.frame lies outside select.start..end")
            return [{"index": r["frame"], "box": (r["x"], r["y"], r["w"], r["h"]), "score": None}]

        def scan():
            found, up = [], self.cfg["face"]["upscale"]
            for f in read(self.src, self.info["width"], self.info["height"], start, end, self.cfg["select"]["scan_step"]):
                found += [{"index": f.index, **{k: d[k] for k in ("box", "score")}} for d in detect.scaled(det, np.clip(to_rgb(f, self.color), 0, 1), up)]
            return found
        found = self.stage("scan for faces", scan)
        with open(self.out / "reports/detections.csv", "w", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(["index", "x", "y", "w", "h", "score"])
            wr.writerows([d["index"], *(round(v, 1) for v in d["box"]), round(d["score"], 4)] for d in found)
        # one seed per place and time window, largest confident faces first
        found.sort(key=lambda d: -d["score"] * min(d["box"][2:]))
        seeds, span = [], self.cfg["select"]["max_window"]
        for d in found:
            x, y, w, h = d["box"]
            if all(abs(d["index"] - s["index"]) > span or np.hypot(x - s["box"][0], y - s["box"][1]) > 3 * max(w, h) for s in seeds):
                seeds.append(d)
        return seeds[:3]

    def _light(self):
        s = self.cfg["scene"]
        if not s["empty"]:
            raise PipelineError("scene.empty is not set (range of person-free frames of the same view)")
        a, b = s["empty"]
        src, info = self.src, self.info
        if s["empty_input"]:
            src = Path(s["empty_input"])
            info, _ = probe(src)
            if (info["width"], info["height"]) != (self.info["width"], self.info["height"]):
                raise PipelineError("the empty scene has another resolution")
        self.plate = scene.plate(read(src, info["width"], info["height"], a, b, max(1, (b - a) // 60)))
        save_png(self.out / DIRS["B"] / "empty_scene_median.png", to_rgb(self.plate, self.color))
        cur = next(iter(read(self.src, self.info["width"], self.info["height"], wanted=[self._ref])))
        shift = scene.camera_shift(self.plate, cur)
        write_json(self.out / "reports/scene.json", {"source": src.name, "empty_frames": [a, b], "camera_shift": shift})
        if not shift["usable"]:
            self.plate = None
            raise PipelineError(f"the camera view differs from the empty scene {shift}; it cannot serve as a reference")
        if not s["wall"]:
            raise PipelineError("scene.wall is not set (polygons on a neutral wall)")
        L = scene.Light(self.plate, self.color, s["wall"], s["white"], s["gamma"])
        write_json(self.out / "reports/scene.json", {"source": src.name, "empty_frames": [a, b], "camera_shift": shift, "wall_fit_residual_log_rgb": L.resid,
                                                     "assumption": "the wall is neutral grey; absolute colour is approximate"})
        return L

    def _windows(self, seeds, det, start, end):
        c, i, cand, self.plate = self.cfg, self.info, [], None
        self._ref = seeds[0]["index"]
        light = self.stage("empty scene and light field", self._light, optional=True)
        parser = self.stage("face parsing model", lambda: detect.Parser(self._dev()), optional=True) if c["face"]["parsing"] else None
        half = c["select"]["max_window"] // 2
        for k, s in enumerate(seeds):
            a, b = max(start, s["index"] - half), min(end, s["index"] + half)
            fr = list(read(self.src, i["width"], i["height"], a, b))
            self._n = n = 2 * int(np.ceil(c["render"]["context"] * max(s["box"][2:]) / 2))
            path = self.stage(f"track head {k + 1}", lambda: track.follow(fr, s["index"] - a, s["box"]))
            by, (bw, bh), rows, prev = {f.index: f for f in fr}, s["box"][2:], [], None
            for idx, (cx, cy, ts) in path.items():
                f, box = by[idx], (cx - bw / 2, cy - bh / 2, bw, bh)
                m = 1.5 * max(bw, bh)
                x, y = int(max(0, cx - m)), int(max(0, cy - m))
                view = np.clip(to_rgb(f, self.color, (x, y, int(min(2 * m, i["width"] - x)), int(min(2 * m, i["height"] - y)))), 0, 1)
                hit = None
                if det:
                    ds = [d for d in detect.scaled(det, view, c["face"]["upscale"], (x, y)) if np.hypot(d["box"][0] + d["box"][2] / 2 - cx, d["box"][1] + d["box"][3] / 2 - cy) < 0.5 * max(bw, bh)]
                    hit = max(ds, key=lambda d: d["score"], default=None)
                parts = parser.visible(self._crop(f, (cx, cy), 1, light)) if parser else None
                rows.append(quality.measure(f, box, ts, hit and hit["landmarks"], (hit["score"] if hit else 0.0) if det else None, parts, prev) | {"subject": k + 1, "frame_id": frame_id(i["sha256"], idx), "_lm": hit and hit["landmarks"]})
                prev = (cx, cy)
            cand.append((fr, path, rows, n))
        if c["face"]["annotations"]:
            for _, _, rows, _ in cand:
                quality.annotate(rows, c["face"]["annotations"])
        top, allrows = [], []
        for k, (fr, path, rows, n) in enumerate(cand):
            r = quality.rank(rows, c["rank"])
            allrows += r
            want = c["select"]["frames"]
            pick = [q for q in r if q["index"] in want] if want else r[:c["rank"]["top"]]
            top.append((fr, path, pick, n))
        self._write_ranking(allrows)
        wanted = sorted({q["index"] for *_, p, _ in top for q in p})
        if not wanted:
            raise PipelineError("none of select.frames is inside the tracked window; check face.roi and select.max_window")
        self.table = self.stage("extract evidence", lambda: extract(self.src, i, self.rows, self.color, self.out / DIRS["A"], wanted))
        for k, (fr, path, pick, self._n) in enumerate(top):
            self._enhance(k + 1, {f.index: f for f in fr}, path, pick, light)

    def _write_ranking(self, rows):
        clean = [{k: v for k, v in r.items() if k != "_lm"} for r in rows]
        write_json(self.out / "reports/ranking.json", clean)
        cols = ["subject", "index", "frame_id", "score", "pose", "face_px", "confidence", "track_score", "sharpness", "blur", "gradient_anisotropy", "displacement_px",
                "mean_luma", "contrast", "occluded", "too_small", "unknown", "note"]
        with open(self.out / "reports/ranking.csv", "w", newline="", encoding="utf-8") as fh:
            wr = csv.writer(fh)
            wr.writerow(cols)
            wr.writerows([";".join(r[c]) if c == "unknown" else round(r[c], 4) if isinstance(r[c], float) else r[c] for c in cols] for r in clean)

    def _crop(self, f, center, scale, light):
        n = self._n
        rgb = np.clip(to_rgb(f, self.color, (0, 0, n, n), scale, center), 0, 1)
        return light.apply(rgb, center[0] - n / 2, center[1] - n / 2, scale) if light else rgb

    def _enhance(self, k, by, path, pick, light):
        c = self.cfg
        crop = lambda idx, s, L: self._crop(by[idx], path[idx][:2], s, L)
        order = sorted(q["index"] for q in pick)
        base = {j: crop(j, 1, light) for j in order}
        step = "light-normalised with the empty scene" if light else "no light correction"
        name = lambda j, m: f"subject{k}/{frame_id(self.info['sha256'], j)}_{m}.png"
        src = lambda j: {"frame_id": frame_id(self.info["sha256"], j), "source_index": j, "head_center": path[j][:2], "crop_px": self._n}

        def views():
            for j in order:
                s = c["render"]["scale"]
                self.save("B", name(j, "plain"), crop(j, s, None), "PROCESSING-RECOVERED", scale=s, method="one Lanczos resampling of the original planes", **src(j))
                if light:
                    self.save("B", name(j, "light"), crop(j, s, light), "PROCESSING-RECOVERED", scale=s, method=step + ", one resampling", **src(j))
        self.stage(f"plain views, subject {k}", views)

        def restore(m):
            R = models.Restorer(m, c["runtime"], c["models"]["codeformer_w"])
            g, meta = R.spec["group"], {"model": m, "weights_sha256": registry.checksum(m), "licence": R.spec["license"], "family": R.spec["family"], "input": step}
            if R.face:
                lm = {q["index"]: q["_lm"] for q in pick}
                xs, how, zoom = zip(*[models.face_input(base[j], None if lm[j] is None else lm[j] - np.array(path[j][:2]) + self._n / 2) for j in order])
                out, native, scale = R(list(xs)), xs, 1
                meta["codeformer_w"] = c["models"]["codeformer_w"] if m == "CodeFormer" else None
            else:
                out, native, scale, how = R([base[j] for j in order]), [base[j] for j in order], R.scale, [None] * len(order)
                zoom = [1.0] * len(order)
            for j, x, o, a, z in zip(order, native, out, how, zoom):
                s = scale
                if scale == 1 and not R.face:  # denoisers keep the native size; enlarge once for viewing
                    s = c["render"]["scale"]
                    o = np.clip(cv2.resize(o, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC), 0, 1)
                self.save(g, name(j, m), o, "MODEL-ESTIMATED", native=x, scale=s, zoom=z, alignment=a, seconds=round(R.stats["seconds"] / len(order), 3),
                          runtime={q: R.stats[q] for q in ("device", "dtype", "peak_vram_mb")}, **meta, **src(j))
        for m in c["models"]["enhance"] + c["models"]["generative"]:
            self.stage(f"{m}, subject {k}", lambda: restore(m), optional=True)

        if c["multiframe"]["enabled"]:
            def multi():
                ref, near = pick[0]["index"], c["multiframe"]["max_frames"]
                ids = sorted(path, key=lambda q: abs(q - ref))[:near]
                r = multiframe.fuse_checked({j: crop(j, 1, light) for j in ids}, ref, c["multiframe"]["min_zncc"], near)
                img = r.pop("image")
                write_json(self.out / f"reports/multiframe_subject{k}.json", r)
                self.log(f"          multi-frame: {'accepted' if r['accepted'] else 'not used'} - {r['reason']}")
                if r["accepted"]:
                    s = c["render"]["scale"]
                    self.save("B", name(ref, "multiframe"), np.clip(cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC), 0, 1), "PROCESSING-RECOVERED",
                              native=crop(ref, 1, light), scale=s, method="agreement-weighted fusion", check=r, **src(ref))
            self.stage(f"multi-frame check, subject {k}", multi)

    def finish(self, status):
        if self.cfg.get("_lpips") and metrics.lpips_problem():
            self.skipped.append({"stage": "LPIPS", "reason": metrics.lpips_problem()})
        after = sha256_file(self.src)
        if after != self.info["sha256"]:
            raise PipelineError("the source file changed during the run")
        man = {"status": status, "pipeline_version": __version__, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "source": self.info["file"],
               "source_sha256": after, "source_unchanged": True, "config": {k: v for k, v in self.cfg.items() if not k.startswith("_")}, "color": self.color,
               "environment": environment(), "seconds": round(time.time() - self.t0, 1), "stage_seconds": self.stage_s, "skipped": self.skipped, "outputs": self.records}
        write_json(self.out / "manifest.json", man)
        (self.out / "REPORT.md").write_text(report(man, self.info), encoding="utf-8")
        self.log(f"[{time.time() - self.t0:6.1f}s] done: {self.out}")
        return man


def report(man, info):
    f = lambda v, n=2: "-" if v is None else f"{v:.{n}f}" if isinstance(v, float) else str(v)
    L = [f"# گزارش اجرا: {man['source']}", "", f"وضعیت: `{man['status']}` | نسخه: {man['pipeline_version']} | زمان: {man['seconds']} ثانیه", "",
         "| مشخصه | مقدار اندازه‌گیری‌شده |", "|---|---|",
         f"| کدک / اندازه | {info['codec']}، {info['width']}×{info['height']} |", f"| فریم / مدت | {info['frame_count']} فریم، {f(info['duration_s'])} ثانیه |",
         f"| نرخ فریم | {info['measured_fps']} ({info['frame_rate_mode']}) |", f"| بیت‌ریت واقعی ویدئو | {info['video_kbps_measured']} kbps |",
         f"| فاصله keyframe | {info['gop']['interval_min']} تا {info['gop']['interval_max']} |", f"| QP میانه | {f((info['slice_qp'] or {}).get('median'))} |",
         f"| محدوده روشنایی | {man['color']['range']} ({man['color']['range_reason']}) |", "", "## خروجی‌ها", "",
         "- `A_original_evidence/`: کپی بدون افت فریم‌ها، شناسه، زمان و هش.", "- `B_non_generative_enhancement/`: بهبود غیرمولد. خروجی مدل‌ها همچنان `MODEL-ESTIMATED` است.",
         "- `C_generative_restoration/`: خروجی مولد با برچسب AI-GENERATED. مدرک نیست.", "",
         "| فایل | برچسب | شباهت به ورودی (SSIM) | جابه‌جایی خطوط، صدک ۹۵ (px) | نسبت جزئیات |", "|---|---|---|---|---|"]
    for r in man["outputs"]:
        q = r.get("change_vs_input")
        L.append(f"| `{r['file']}` | {r['label']} | " + (f"{q['consistency_ssim']:.3f} | {q['geometry_shift']['p95_px']:.2f} | {q['fine_detail_ratio']:.2f} |" if q else "- | - | - |"))
    L += ["", "این اعداد فقط فاصله از تصویر ورودی را نشان می‌دهند، نه درستی جزئیات یا هویت را."]
    if man["skipped"]:
        L += ["", "## مراحل انجام‌نشده", ""] + [f"- {s['stage']}: {s['reason']}" for s in man["skipped"]]
    return "\n".join(L) + "\n"


def run_one(src, out, cfg, log=print):
    r = Run(src, out, cfg, log)
    try:
        return r.execute()
    except Exception as e:
        write_json(r.out / "FAILED.json", {"error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc().splitlines()[-12:], "stage_seconds": r.stage_s})
        raise


def run_many(src, out, cfg, log=print):
    """A folder is processed file by file; one bad file does not stop the others, and failures are listed."""
    src, out = Path(src), Path(out)
    if not src.is_dir():
        return {src.name: run_one(src, out, cfg, log)["status"]}
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in VIDEO)
    if not files:
        raise PipelineError(f"no video file in {src}")
    res, out = {}, new_run_dir(out)
    for p in files:
        log(f"=== {p.name}")
        try:
            res[p.name] = run_one(p, out / p.name.replace(".", "_"), cfg, log)["status"]
        except Exception as e:
            res[p.name] = f"FAILED: {type(e).__name__}: {e}"
            log(res[p.name])
    write_json(out / "batch.json", res)
    return res
