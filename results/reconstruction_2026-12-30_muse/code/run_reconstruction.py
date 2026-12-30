#!/usr/bin/env python3
"""Advanced forensic reconstruction experiment, cam3, 2026-12-30.

Four separated paths on identical anchors:
 A SOURCE-OBSERVED baseline, B classical, C multi-frame, D MODEL-ESTIMATED SR.
Originals are read-only. Frame indices are clip-local and were verified
against the burned-in OSD (see FINAL_REPORT_FA.md): the clip named
01-56-32_to_41 actually starts at OSD 01:56:29 (12 s), so OSD 01:56:37
is clip t=8.0 s / frame 200, and the sharpest profile precedes it.
"""
import argparse, csv, hashlib, json, os, platform, resource, sys, time
import cv2, numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODELS = os.path.expanduser("~/workspace/tools/cctv-models")
FSRCNN = os.path.join(ROOT, "CLIPS/RECON_2026-12-29_MUSE/work/FSRCNN_x4.pb")

CASES = {
    "second_0156": dict(
        clip="CLIPS/cam3_01-56-32_to_41_orig_hevc_audio.mp4",
        dav="cam3_01-55_02-00.dav", ss_s=90, anchor=185, window=(165, 192),
        center_frame=200, roi=(850, 620, 350, 300), ecc_box=(140, 130, 110, 110),
        mask_center=(190, 185), mask_axes=(72, 62), deblue=True,
        regions={"hat": (150, 140, 82, 48), "ear_sideburn": (158, 170, 42, 42),
                 "nose_profile": (175, 168, 42, 52), "mustache_mouth_hand": (168, 192, 52, 48),
                 "jaw_neck_collar": (160, 202, 76, 56)}),
    "first_0150": dict(
        clip="CLIPS/cam3_01-50-19_to_24_orig_hevc_audio.mp4",
        dav="cam3_01-50_01-55.dav", ss_s=17, anchor=115, window=(100, 122),
        center_frame=117, roi=(1350, 760, 450, 320), ecc_box=(140, 100, 190, 220),
        mask_center=(225, 215), mask_axes=(108, 108), deblue=False,
        regions={"hat": (145, 105, 160, 110), "hand_eye_occlusion": (170, 165, 180, 120),
                 "nose": (245, 248, 62, 58), "mustache_mouth": (238, 278, 70, 42),
                 "collar_jaw": (140, 272, 130, 48)}),
    "cam1_0142": dict(
        clip="CLIPS/cam1_01-42-39_to_56_orig_hevc.mp4",
        dav="cam1_01-40_01-45.dav", ss_s=157, anchor=410, window=(400, 435),
        center_frame=395, roi=(1320, 300, 320, 320), ecc_box=(120, 85, 110, 140),
        mask_center=(165, 155), mask_axes=(58, 75), deblue=False,
        regions={"hat_cap": (138, 88, 62, 46), "face": (142, 118, 58, 56),
                 "torso": (132, 158, 84, 92), "legs": (138, 240, 72, 76)}),
    "cam7_exit_0210": dict(
        clip="CLIPS/cam7_02-10-02_to_08_orig_hevc.mp4",
        dav="cam7_02-10_02-14.dav", ss_s=0, anchor=50, window=(35, 65),
        center_frame=50, roi=(760, 600, 580, 480), ecc_box=(195, 235, 190, 205),
        mask_center=(288, 338), mask_axes=(95, 98), deblue=False,
        regions={"hat_head": (248, 238, 72, 72), "torso": (238, 300, 96, 104),
                 "sack_arm": (318, 300, 112, 92), "legs": (248, 392, 84, 84)}),
    "cam7_facing_0210": dict(
        clip="CLIPS/cam7_02-10-31_to_39_orig_hevc.mp4",
        dav="cam7_02-10_02-14.dav", ss_s=29, anchor=115, window=(100, 130),
        center_frame=115, roi=(700, 620, 560, 460), ecc_box=(385, 135, 140, 190),
        mask_center=(452, 228), mask_axes=(62, 92), deblue=False,
        regions={"hat_head": (418, 138, 72, 72), "face": (428, 168, 54, 54),
                 "torso": (408, 205, 96, 112), "legs": (418, 308, 76, 92)}),
}

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()

def read_frames(path, lo, hi):
    """Sequential decode (no seek): exact clip-local indices."""
    cap = cv2.VideoCapture(path); out = {}; i = 0
    while i <= hi:
        ok, fr = cap.read()
        if not ok:
            break
        if i >= lo:
            out[i] = fr
        i += 1
    cap.release()
    if len(out) != hi - lo + 1:
        raise RuntimeError(f"{path}: decoded {len(out)} of {hi-lo+1} frames")
    return out

def gray(im):
    return cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)

def ssim(a, b):
    a, b = gray(a).astype(np.float64), gray(b).astype(np.float64)
    k = (11, 11); s = 1.5
    ma, mb = cv2.GaussianBlur(a, k, s), cv2.GaussianBlur(b, k, s)
    va = cv2.GaussianBlur(a*a, k, s) - ma*ma
    vb = cv2.GaussianBlur(b*b, k, s) - mb*mb
    cov = cv2.GaussianBlur(a*b, k, s) - ma*mb
    c1, c2 = (0.01*255)**2, (0.03*255)**2
    return float((((2*ma*mb+c1)*(2*cov+c2))/((ma*ma+mb*mb+c1)*(va+vb+c2))).mean())

def metrics(ref, im, mask=None):
    d = ref.astype(np.float64) - im.astype(np.float64)
    mse = float((d*d).mean())
    ea = cv2.Canny(gray(ref), 50, 150).astype(np.float64).ravel()
    eb = cv2.Canny(gray(im), 50, 150).astype(np.float64).ravel()
    edge = float(np.corrcoef(ea, eb)[0, 1]) if ea.std() and eb.std() else 0.0
    lap = cv2.Laplacian(gray(im), cv2.CV_32F)
    m = mask > 0.5 if mask is not None else np.ones(lap.shape, bool)
    return dict(psnr_vs_ref=round(10*np.log10(255*255/mse), 2) if mse else 99.0,
                ssim_vs_ref=round(ssim(ref, im), 4), edge_corr=round(edge, 4),
                laplacian_var=round(float(lap[m].var()), 1),
                noise_mad=round(float(np.median(np.abs(lap[m]))/0.6745), 2),
                mean_abs_diff=round(float(np.abs(d).mean()), 2))

def label(im, text, color):
    bar = np.zeros((40, im.shape[1], 3), np.uint8); bar[:] = color
    cv2.putText(bar, text, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
    return np.vstack([bar, im])

def deblue(im, mask):
    """Capped gray-world on the head mask; blue LED cast only."""
    out = im.astype(np.float32); means = [out[..., c][mask > 0.5].mean() for c in range(3)]
    target = float(np.mean(means)); gains = []
    for c in range(3):
        g = float(np.clip(target/max(means[c], 1), 0.72, 1.35)); gains.append(round(g, 3))
        out[..., c] = np.clip(out[..., c]*g, 0, 255)
    return out.astype(np.uint8), gains

def classical(im, mask, do_deblue):
    gains = None; base = im
    if do_deblue:
        base, gains = deblue(base, mask)
    den = cv2.fastNlMeansDenoisingColored(base, None, 4, 4, 7, 21)
    lab = cv2.cvtColor(den, cv2.COLOR_BGR2LAB); l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(4, 4)).apply(l)
    enh = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
    blur = cv2.GaussianBlur(enh, (0, 0), 1.0)
    sharp = cv2.addWeighted(enh, 1.25, blur, -0.25, 0)
    return sharp, gains

def richardson_lucy(im, iters=10, sigma=0.8):
    """Separate deblur experiment; PSF is assumed, NOT measured."""
    k = cv2.getGaussianKernel(7, sigma); psf = (k @ k.T).astype(np.float32)
    out = []
    for c in range(3):
        est = im[..., c].astype(np.float32)/255.0 + 1e-6
        obs = est.copy()
        for _ in range(iters):
            conv = cv2.filter2D(est, -1, psf, borderType=cv2.BORDER_REFLECT)
            est *= cv2.filter2D(obs/np.maximum(conv, 1e-6), -1, psf,
                                borderType=cv2.BORDER_REFLECT)
        out.append(np.clip(est*255, 0, 255))
    return np.dstack(out).astype(np.uint8)

def head_mask(shape, center, axes):
    m = np.zeros(shape[:2], np.float32)
    cv2.ellipse(m, center, axes, 0, 0, 360, 1.0, -1)
    return cv2.GaussianBlur(m, (0, 0), 5)

def align_all(crops, anchor_i, ecc_box, method):
    """Return aligned crops + per-frame stats. Anchor geometry is preserved."""
    anchor = crops[anchor_i]; ag = gray(anchor)
    ex, ey, ew, eh = ecc_box; agb = ag[ey:ey+eh, ex:ex+ew]
    dis = cv2.DISOpticalFlow_create(cv2.DISOpticalFlow_PRESET_MEDIUM) if method == "dis" else None
    aligned, stats = {}, []
    for i, c in sorted(crops.items()):
        g = gray(c); warp = np.eye(2, 3, dtype=np.float32); cc = None; shift = 0.0
        try:
            if method in ("ecc_t", "ecc_a"):
                mode = cv2.MOTION_TRANSLATION if method == "ecc_t" else cv2.MOTION_AFFINE
                crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-6)
                cc, w2 = cv2.findTransformECC(agb, g[ey:ey+eh, ex:ex+ew], warp.copy(), mode, crit, None, 5)
                warp = w2; warp[0, 2] += ex - (warp[0, 0]*ex + warp[0, 1]*ey)
                warp[1, 2] += ey - (warp[1, 0]*ex + warp[1, 1]*ey)
                al = cv2.warpAffine(c, warp, (c.shape[1], c.shape[0]),
                                    flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
                                    borderMode=cv2.BORDER_REPLICATE)
                shift = float(np.hypot(warp[0, 2], warp[1, 2]))
            elif method == "phase":
                (dx, dy), cc = cv2.phaseCorrelate(np.float32(agb), np.float32(g[ey:ey+eh, ex:ex+ew]))
                warp[0, 2], warp[1, 2] = dx, dy; shift = float(np.hypot(dx, dy))
                al = cv2.warpAffine(c, warp, (c.shape[1], c.shape[0]),
                                    flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
                                    borderMode=cv2.BORDER_REPLICATE)
            elif method == "dis":
                flow = dis.calc(ag, g, None)
                yy, xx = np.mgrid[0:c.shape[0], 0:c.shape[1]].astype(np.float32)
                al = cv2.remap(c, xx + flow[..., 0], yy + flow[..., 1], cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)
                shift = float(np.median(np.hypot(flow[..., 0], flow[..., 1])))
                cc = float(np.corrcoef(ag.ravel(), gray(al).ravel())[0, 1])
            else:
                al = c.copy(); cc = float(np.corrcoef(ag.ravel(), g.ravel())[0, 1])
        except cv2.error as e:
            stats.append(dict(frame=i, method=method, used=False, error=str(e)[:120])); continue
        resid = float(np.abs(gray(al).astype(np.float32) - ag.astype(np.float32))[
            ey:ey+eh, ex:ex+ew].mean())
        used = bool(shift <= 28 and resid <= 26)
        stats.append(dict(frame=i, method=method, ecc_or_corr=None if cc is None else round(float(cc), 4),
                          shift_px=round(shift, 2), residual_mae=round(resid, 2), used=used))
        if used:
            aligned[i] = al
    return aligned, stats

def fuse(aligned, anchor, mask, mode="trimmed"):
    stack = np.stack([aligned[i].astype(np.float32) for i in sorted(aligned)])
    if mode == "median":
        fused = np.median(stack, axis=0)
    elif mode == "mean":
        fused = stack.mean(axis=0)
    else:
        srt = np.sort(stack, axis=0); k = max(1, int(len(stack)*0.2))
        fused = srt[k:len(stack)-k].mean(axis=0) if len(stack) > 2*k else stack.mean(axis=0)
    fused = fused*mask[..., None] + anchor.astype(np.float32)*(1-mask[..., None])
    return np.clip(fused, 0, 255).astype(np.uint8)

def sr(im, model_path, name):
    if not os.path.isfile(model_path):
        raise FileNotFoundError(model_path)
    impl = cv2.dnn_superres.DnnSuperResImpl_create()
    impl.readModel(model_path); impl.setModel(name, 4)
    return impl.upsample(im)

def save(rel, im):
    p = os.path.join(OUT, rel); os.makedirs(os.path.dirname(p), exist_ok=True)
    if not cv2.imwrite(p, im):
        raise RuntimeError(p)
    return rel

def panel(im, w=520, h=560):
    r = cv2.resize(im, (w, int(im.shape[0]*w/im.shape[1])), interpolation=cv2.INTER_LANCZOS4)
    if r.shape[0] < h:
        r = np.vstack([r, np.zeros((h-r.shape[0], w, 3), np.uint8)])
    return r[:h]

def inventory():
    rows = []
    for base, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in (".git",) and
                   os.path.relpath(os.path.join(base, d), ROOT) !=
                   os.path.relpath(OUT, ROOT)]
        for fn in sorted(files):
            p = os.path.join(base, fn); rel = os.path.relpath(p, ROOT)
            ext = os.path.splitext(fn)[1].lower(); dims = ""
            if ext in (".png", ".jpg", ".jpeg"):
                im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
                dims = f"{im.shape[1]}x{im.shape[0]}" if im is not None else "UNREADABLE"
            low = rel.lower()
            if any(k in low for k in ("ai", "gfpgan", "codeformer", "restoreformer",
                                      "reconstruction", "span", "esrgan", "face_v4")):
                prov = "MODEL-ESTIMATED-or-mixed-UNVERIFIED"
            elif "orig_hevc" in low or "lossless" in low:
                prov = "SOURCE-OBSERVED"
            elif any(k in low for k in ("fused", "enhanced", "master", "refined")):
                prov = "PROCESSING-RECOVERED-or-mixed-UNVERIFIED"
            else:
                prov = "UNVERIFIED"
            rows.append(dict(path=rel, bytes=os.path.getsize(p), sha256=sha(p),
                             dimensions=dims, provenance_class=prov))
    with open(os.path.join(OUT, "asset_inventory.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    return dict(files=len(rows), total_bytes=sum(r["bytes"] for r in rows))

def run_case(name, cfg, log):
    t0 = time.time(); clip = os.path.join(ROOT, cfg["clip"])
    frames = read_frames(clip, cfg["window"][0], cfg["window"][1])
    center = read_frames(clip, cfg["center_frame"], cfg["center_frame"])[cfg["center_frame"]]
    x, y, w, h = cfg["roi"]
    crops = {i: f[y:y+h, x:x+w].copy() for i, f in frames.items()}
    anchor = crops[cfg["anchor"]]; mask = head_mask(anchor.shape, cfg["mask_center"], cfg["mask_axes"])
    case = dict(clip=cfg["clip"], clip_sha256=sha(clip), dav_source=cfg["dav"],
                clip_ss_s_in_dav=cfg["ss_s"], anchor_clip_frame=cfg["anchor"],
                anchor_clip_t_s=cfg["anchor"]/25, center_clip_frame=cfg["center_frame"],
                window_clip_frames=list(cfg["window"]), roi_xywh=list(cfg["roi"]),
                outputs={}, methods={}, regions={})
    # A baseline
    case["outputs"]["A_raw"] = save(f"A_source_baseline/{name}_raw_anchor_SOURCE-OBSERVED.png", anchor)
    case["outputs"]["A_center"] = save(
        f"A_source_baseline/{name}_center_frame_SOURCE-OBSERVED.png", center[y:y+h, x:x+w])
    up_nn = cv2.resize(anchor, (w*4, h*4), interpolation=cv2.INTER_NEAREST)
    case["outputs"]["A_nn_x4"] = save(f"A_source_baseline/{name}_nearest_x4_SOURCE-OBSERVED.png",
                                      label(up_nn, "A SOURCE nearest x4 (no new detail)", (40, 90, 40)))
    # B classical (+ RL as separate assumed-PSF experiment)
    b_img, gains = classical(anchor, mask, cfg["deblue"])
    case["deblue_gains_bgr"] = gains
    case["outputs"]["B_classical"] = save(f"B_classical/{name}_classical_PROCESSING-RECOVERED.png", b_img)
    rl = richardson_lucy(b_img)
    case["outputs"]["B_rl"] = save(f"B_classical/{name}_richardson_lucy_assumed_psf_UNVERIFIED.png", rl)
    case["methods"]["B_classical"] = metrics(anchor, b_img, mask)
    case["methods"]["B_rl_assumed_psf"] = metrics(anchor, rl, mask)
    # C multi-frame: compare alignment methods, then fusion modes
    cand = {}
    for method in ("none", "phase", "ecc_t", "ecc_a", "dis"):
        tm = time.time(); aligned, stats = align_all(crops, cfg["anchor"], cfg["ecc_box"], method)
        if len(aligned) < 3:
            case["methods"][f"C_{method}"] = dict(frames_used=len(aligned), failed=True); continue
        fused = fuse(aligned, anchor, mask, "trimmed")
        cand[method] = (aligned, fused)
        case["methods"][f"C_{method}_trimmed"] = dict(
            frames_used=len(aligned), frames_total=len(crops),
            runtime_s=round(time.time()-tm, 2), **metrics(anchor, fused, mask), frame_stats=stats)
    # chosen: ECC translation (geometry-preserving; DIS kept as comparison)
    aligned, fused_raw = cand["ecc_t"]
    for mode in ("median", "mean", "trimmed"):
        f_img = fuse(aligned, anchor, mask, mode)
        case["methods"][f"C_ecc_t_fusion_{mode}"] = metrics(anchor, f_img, mask)
    c_img, _ = classical(fused_raw, mask, cfg["deblue"])
    case["outputs"]["C_fused_raw"] = save(f"C_multiframe/{name}_ecc_trimmed_fusion_PROCESSING-RECOVERED.png", fused_raw)
    case["outputs"]["C_final"] = save(f"C_multiframe/{name}_fusion_plus_classical_PROCESSING-RECOVERED.png", c_img)
    dis_img, _ = classical(cand["dis"][1], mask, cfg["deblue"])
    case["outputs"]["C_dis"] = save(f"C_multiframe/{name}_dis_flow_fusion_PROCESSING-RECOVERED.png", dis_img)
    case["methods"]["C_final"] = metrics(anchor, c_img, mask)
    case["methods"]["C_dis_final"] = metrics(anchor, dis_img, mask)
    # ghosting / disagreement map: per-pixel std across aligned stack
    stack = np.stack([aligned[i].astype(np.float32) for i in sorted(aligned)])
    std = np.clip(stack.std(axis=0).mean(axis=2)*4, 0, 255).astype(np.uint8)
    case["outputs"]["C_std_map"] = save(f"C_multiframe/{name}_aligned_stack_std_x4.png",
                                        cv2.applyColorMap(std, cv2.COLORMAP_INFERNO))
    # leave-one-frame-out stability + held-out residual
    lofo, lofo_imgs = [], []
    for held in sorted(aligned):
        if held == cfg["anchor"]:
            continue
        sub = {i: v for i, v in aligned.items() if i != held}
        f_img = fuse(sub, anchor, mask, "trimmed"); lofo_imgs.append(f_img.astype(np.float32))
        lofo.append(dict(held_out_frame=held, **metrics(aligned[held], f_img, mask)))
    lofo_std = np.stack(lofo_imgs).std(axis=0)
    case["lofo"] = dict(n=len(lofo), per_frame=lofo,
                        mean_psnr_vs_heldout=round(float(np.mean([r["psnr_vs_ref"] for r in lofo])), 2),
                        mean_ssim_vs_heldout=round(float(np.mean([r["ssim_vs_ref"] for r in lofo])), 4),
                        lofo_output_std_mean=round(float(lofo_std.mean()), 3),
                        lofo_output_std_p95=round(float(np.percentile(lofo_std, 95)), 3))
    # D AI SR: three small learned models on C, disagreement = instability
    d_imgs = {}
    for mname, path in (("fsrcnn", FSRCNN), ("espcn", os.path.join(MODELS, "ESPCN_x4.pb")),
                        ("lapsrn", os.path.join(MODELS, "LapSRN_x4.pb"))):
        tm = time.time(); up = sr(c_img, path, mname); d_imgs[mname] = up
        case["outputs"][f"D_{mname}"] = save(
            f"D_ai_estimated/{name}_{mname}_x4_MODEL-ESTIMATED.png",
            label(up, f"D {mname.upper()} x4 MODEL-ESTIMATED - NOT VERIFIED", (30, 30, 170)))
        down = cv2.resize(up, (w, h), interpolation=cv2.INTER_AREA)
        case["methods"][f"D_{mname}_reprojection"] = dict(
            runtime_s=round(time.time()-tm, 2), model_sha256=sha(path),
            **metrics(c_img, down, mask))
    dstack = np.stack([d_imgs[k].astype(np.float32) for k in sorted(d_imgs)])
    dstd = np.clip(dstack.std(axis=0).mean(axis=2)*3, 0, 255).astype(np.uint8)
    case["outputs"]["D_disagreement"] = save(f"D_ai_estimated/{name}_sr_model_disagreement_x3.png",
                                             cv2.applyColorMap(dstd, cv2.COLORMAP_INFERNO))
    case["sr_disagreement_std_mean"] = round(float(dstack.std(axis=0).mean()), 3)
    # same-size comparison sheet A|B|C|D(FSRCNN)
    sheet = np.hstack([panel(label(anchor, "A raw SOURCE-OBSERVED", (40, 90, 40))),
                       panel(label(b_img, "B classical PROCESSING-RECOVERED", (120, 70, 20))),
                       panel(label(c_img, "C multiframe PROCESSING-RECOVERED", (140, 90, 10))),
                       panel(label(d_imgs["fsrcnn"], "D FSRCNN MODEL-ESTIMATED", (30, 30, 170)))])
    case["outputs"]["comparison"] = save(f"comparison/{name}_ABCD_same_display_size.png", sheet)
    # frame contact sheet (used/rejected marked by ECC stats)
    used = {s["frame"]: s["used"] for s in case["methods"]["C_ecc_t_trimmed"]["frame_stats"]}
    tiles = []
    for i in sorted(crops):
        t = cv2.resize(crops[i], (260, int(260*h/w)), interpolation=cv2.INTER_AREA)
        col = (0, 200, 0) if used.get(i) else (0, 0, 220)
        cv2.rectangle(t, (0, 0), (t.shape[1]-1, t.shape[0]-1), col, 3)
        cv2.putText(t, f"f{i}", (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        tiles.append(t)
    cols = 7; rows = (len(tiles)+cols-1)//cols
    cs = np.zeros((rows*tiles[0].shape[0], cols*tiles[0].shape[1], 3), np.uint8)
    for i, t in enumerate(tiles):
        cs[(i//cols)*t.shape[0]:(i//cols+1)*t.shape[0], (i%cols)*t.shape[1]:(i%cols+1)*t.shape[1]] = t
    case["outputs"]["frames_sheet"] = save(f"comparison/{name}_frames_used_green_rejected_red.png", cs)
    # region crops from A/B/C/D at identical coordinates (D scaled x4)
    for rname, (rx, ry, rw, rh) in cfg["regions"].items():
        parts = []
        for tag, im, sc in (("A", anchor, 1), ("B", b_img, 1), ("C", c_img, 1),
                            ("D", d_imgs["fsrcnn"], 4)):
            c = im[ry*sc:(ry+rh)*sc, rx*sc:(rx+rw)*sc]
            c = cv2.resize(c, (320, int(320*rh/rw)), interpolation=cv2.INTER_NEAREST if tag == "A"
                           else cv2.INTER_LANCZOS4)
            parts.append(label(c, f"{tag} {rname}", (60, 60, 60)))
        case["regions"][rname] = save(f"regions/{name}_{rname}_ABCD.png", np.hstack(parts))
    # synthetic degradation: anchor ROI as pseudo-HR, x4 down + blur/noise
    rng = np.random.default_rng(7)
    lr = cv2.resize(anchor, (w//4, h//4), interpolation=cv2.INTER_AREA)
    lr = cv2.GaussianBlur(lr, (3, 3), 0.7)
    lr = np.clip(lr.astype(np.float32) + rng.normal(0, 4, lr.shape), 0, 255).astype(np.uint8)
    synth = {}
    for tag, up in (("bicubic", cv2.resize(lr, (w, h), interpolation=cv2.INTER_CUBIC)),
                    ("fsrcnn", cv2.resize(sr(lr, FSRCNN, "fsrcnn"), (w, h))),
                    ("espcn", cv2.resize(sr(lr, os.path.join(MODELS, "ESPCN_x4.pb"), "espcn"), (w, h))),
                    ("lapsrn", cv2.resize(sr(lr, os.path.join(MODELS, "LapSRN_x4.pb"), "lapsrn"), (w, h)))):
        synth[tag] = metrics(anchor, up, mask)
    case["synthetic_degradation_x4"] = synth
    case["runtime_s"] = round(time.time()-t0, 2)
    log[name] = case

def selftest():
    a = np.zeros((60, 80, 3), np.uint8); cv2.circle(a, (40, 30), 12, (200, 200, 200), -1)
    b = np.roll(a, 3, axis=1)
    crops = {0: a, 1: b, 2: a.copy()}
    aligned, stats = align_all(crops, 0, (10, 5, 60, 50), "ecc_t")
    assert len(aligned) >= 2 and ssim(a, a) > 0.999
    print("selftest ok", [(s["frame"], s["used"]) for s in stats])

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--skip-inventory", action="store_true")
    ap.add_argument("--cases", default=""); args = ap.parse_args()
    if args.selftest:
        selftest(); return
    t0 = time.time(); log = dict(
        date="2026-12-30", opencv=cv2.__version__, python=sys.version.split()[0],
        platform=platform.platform(), cpu_count=os.cpu_count(), gpu="none detected",
        provenance_classes=["SOURCE-OBSERVED", "PROCESSING-RECOVERED",
                            "MODEL-ESTIMATED", "UNVERIFIED"])
    if not args.skip_inventory:
        log["asset_inventory"] = inventory()
    selected = [c for c in args.cases.split(",") if c] or list(CASES)
    for name, cfg in [(n, CASES[n]) for n in selected]:
        run_case(name, cfg, log); print(name, "done", log[name]["runtime_s"], "s", flush=True)
    log["total_runtime_s"] = round(time.time()-t0, 2)
    log["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024, 1)
    log["external_cost"] = 0
    mpath = os.path.join(OUT, "run_manifest.json")
    if selected != list(CASES) and os.path.isfile(mpath):
        with open(mpath) as f:
            old = json.load(f)
        old.update(log); log = old
    with open(mpath, "w") as f:
        json.dump(log, f, indent=1, ensure_ascii=False)
    print("total", log["total_runtime_s"], "s peak_rss_mb", log["peak_rss_mb"])

if __name__ == "__main__":
    main()