#!/usr/bin/env python3
"""Phase 2: two independent targets (clip frame 200 = OSD 01:56:37 and
profile frame 185), six-method same-crop matrix, controlled model-estimate
blend strengths, named final deliverables, verification manifest."""
import importlib.util, json, os, sys, time
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.dirname(HERE)
REPO = os.path.abspath(os.path.join(OUT, "..", ".."))
spec = importlib.util.spec_from_file_location("rr", os.path.join(HERE, "run_reconstruction.py"))
rr = importlib.util.module_from_spec(spec); spec.loader.exec_module(rr)

CLIP = "CLIPS/cam3_01-56-32_to_41_orig_hevc_audio.mp4"
ROI = (850, 620, 350, 300)
ECC_BOX = (140, 130, 110, 110)
MASK_C, MASK_A = (190, 185), (72, 62)
REGIONS = {"hat": (150, 140, 82, 48), "ear_sideburn": (158, 170, 42, 42),
           "nose_profile": (175, 168, 42, 52), "mustache_mouth_hand": (168, 192, 52, 48),
           "jaw_neck_collar": (160, 202, 76, 56)}
TARGETS = {
    "target_200": dict(anchor=200, window=(188, 212), osd="01:56:37", pts_s=8.0),
    "profile_185": dict(anchor=185, window=(165, 192), osd="01:56:36", pts_s=7.4),
}
FINAL = os.path.join(OUT, "final_phase2")
os.makedirs(FINAL, exist_ok=True)
os.makedirs(os.path.join(FINAL, "enlarged"), exist_ok=True)

def label(img, text, color=(40, 40, 40)):
    bar = np.full((34, img.shape[1], 3), color, np.uint8)
    cv2.putText(bar, text, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
    return np.vstack([bar, img])

def main():
    t0 = time.time()
    os.chdir(REPO)
    frames = rr.read_frames(CLIP, 160, 215)
    log = {"clip": CLIP, "clip_sha256": rr.sha(CLIP), "roi": ROI,
           "seed": "deterministic models; no sampling seed", "targets": {}}
    panels = {}
    for name, cfg in TARGETS.items():
        lo, hi = cfg["window"]; anchor = cfg["anchor"]
        x, y, w, h = ROI
        crops = {i: frames[i][y:y+h, x:x+w].copy() for i in range(lo, hi + 1)}
        ref = crops[anchor]
        mask = rr.head_mask(ref.shape, MASK_C, MASK_A)
        classical, gains = rr.classical(ref, mask, True)
        methods = {}
        for mode in ("ecc_t", "dis", "ecc_a"):
            aligned, stats = rr.align_all(crops, anchor, ECC_BOX, mode)
            fused = rr.fuse(aligned, ref, mask, "trimmed")
            final, _ = rr.classical(fused, mask, True)
            methods[mode] = dict(img=final, used=sum(s["used"] for s in stats),
                                 total=len(stats), stats=stats,
                                 metrics=rr.metrics(classical, final))
        # controlled model estimate: FSRCNN x4 on ECC result, 3 blend strengths
        sr = rr.sr(methods["ecc_t"]["img"], rr.FSRCNN, "fsrcnn")
        sr_down = cv2.resize(sr, (ROI[2], ROI[3]), interpolation=cv2.INTER_AREA)
        blends = {}
        for alpha in (0.25, 0.5, 1.0):
            b = cv2.addWeighted(sr_down, alpha, methods["ecc_t"]["img"], 1 - alpha, 0)
            blends[str(alpha)] = dict(metrics_vs_c=rr.metrics(methods["ecc_t"]["img"], b))
            cv2.imwrite(os.path.join(FINAL, f"{name}_model_estimate_blend{int(alpha*100)}.png"),
                        label(b, f"{name} MODEL-ESTIMATE blend {alpha}", (30, 30, 160)))
        cv2.imwrite(os.path.join(FINAL, "enlarged", f"{name}_model_estimate_x4.png"),
                    label(sr, f"{name} MODEL-ESTIMATE FSRCNN x4", (30, 30, 160)))
        imgs = {"SOURCE": ref, "CLASSICAL": classical,
                "MULTI-FRAME ECC": methods["ecc_t"]["img"],
                "MULTI-FRAME DIS": methods["dis"]["img"],
                "ECC AFFINE": methods["ecc_a"]["img"],
                "MODEL ESTIMATE": sr_down}
        panels[name] = imgs
        prefix = "final_target_200" if name == "target_200" else "final_profile_185"
        cv2.imwrite(os.path.join(FINAL, f"{prefix}_source.png"), ref)
        cv2.imwrite(os.path.join(FINAL, f"{prefix}_classical.png"), classical)
        cv2.imwrite(os.path.join(FINAL, f"{prefix}_multiframe.png"), methods["ecc_t"]["img"])
        for k, img in imgs.items():
            big = cv2.resize(img, (ROI[2] * 3, ROI[3] * 3), interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(os.path.join(FINAL, "enlarged", f"{name}_{k.lower().replace(' ', '_')}_x3_nearest.png"), big)
        log["targets"][name] = dict(anchor=anchor, window=cfg["window"], osd=cfg["osd"],
            pts_s=cfg["pts_s"], deblue_gains_bgr=[round(float(g), 4) for g in gains],
            methods={m: {k: v for k, v in d.items() if k not in ("img", "stats")}
                     for m, d in methods.items()},
            frame_stats={m: d["stats"] for m, d in methods.items()},
            model_blends=blends)
        print(name, {m: f"{d['used']}/{d['total']}" for m, d in methods.items()})
    # six-method matrix, identical crop/size for both targets
    rows = []
    for name in TARGETS:
        row = [label(panels[name][k], f"{name} f{TARGETS[name]['anchor']} {k}",
                     (30, 30, 160) if k == "MODEL ESTIMATE" else (40, 40, 40))
               for k in ("SOURCE", "CLASSICAL", "MULTI-FRAME ECC",
                         "MULTI-FRAME DIS", "ECC AFFINE", "MODEL ESTIMATE")]
        rows.append(np.hstack(row))
    cv2.imwrite(os.path.join(FINAL, "final_comparison_contact_sheet.png"), np.vstack(rows))
    # face regions: both targets x SOURCE/CLASSICAL/ECC/MODEL, same boxes
    rows = []
    for rname, (x, y, w, h) in REGIONS.items():
        row = []
        for name in TARGETS:
            for k in ("SOURCE", "CLASSICAL", "MULTI-FRAME ECC", "MODEL ESTIMATE"):
                c = panels[name][k][y:y + h, x:x + w]
                c = cv2.resize(c, (w * 4, h * 4), interpolation=cv2.INTER_NEAREST)
                short = {"SOURCE": "SRC", "CLASSICAL": "CLS", "MULTI-FRAME ECC": "ECC",
                         "MODEL ESTIMATE": "MODEL"}[k]
                row.append(label(c, f"f{TARGETS[name]['anchor']} {short} {rname}",
                                 (30, 30, 160) if k == "MODEL ESTIMATE" else (40, 40, 40)))
        rows.append(np.hstack(row))
    width = max(r.shape[1] for r in rows)
    rows = [cv2.copyMakeBorder(r, 0, 0, 0, width - r.shape[1], cv2.BORDER_CONSTANT) for r in rows]
    cv2.imwrite(os.path.join(FINAL, "final_face_regions_comparison.png"), np.vstack(rows))
    # verification: every final png opens, sizes, source untouched hash
    checks = {}
    for f in sorted(os.listdir(FINAL)):
        if f.endswith(".png"):
            im = cv2.imread(os.path.join(FINAL, f))
            checks[f] = None if im is None else list(im.shape)
    assert all(v for v in checks.values()), checks
    # frame 200 must differ from 185 (not a copy)
    a = cv2.imread(os.path.join(FINAL, "final_target_200_source.png"))
    b = cv2.imread(os.path.join(FINAL, "final_profile_185_source.png"))
    log["verification"] = dict(png_shapes=checks,
        source200_vs_185_mean_abs_diff=round(float(np.abs(a.astype(int) - b.astype(int)).mean()), 3),
        clip_sha256_after=rr.sha(CLIP), runtime_s=round(time.time() - t0, 2))
    assert log["verification"]["clip_sha256_after"] == log["clip_sha256"]
    assert log["verification"]["source200_vs_185_mean_abs_diff"] > 1.0
    with open(os.path.join(FINAL, "phase2_manifest.json"), "w") as f:
        json.dump(log, f, indent=1, ensure_ascii=False)
    print("verified", len(checks), "pngs; 200-vs-185 diff",
          log["verification"]["source200_vs_185_mean_abs_diff"],
          "runtime", log["verification"]["runtime_s"])

if __name__ == "__main__":
    main()
