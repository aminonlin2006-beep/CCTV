import os, json, time, cv2, numpy as np, pandas as pd
import onnxruntime as ort
from skimage.restoration import richardson_lucy
from skimage.metrics import structural_similarity as ssim, peak_signal_noise_ratio as psnr
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJ = "/home/antigravity/CCTV_FORENSIC_PROJECT"
IN_C3 = os.path.join(PROJ, "extracted_frames", "additional_cameras", "cam3_w1_dense_25fps")
MODELS = os.path.join(PROJ, "models")
OUT_FACE = os.path.join(PROJ, "face_regions", "cam3_tracked_heads")
OUT_CONS = os.path.join(PROJ, "conservative_restoration", "cam3_suspect")
OUT_MF = os.path.join(PROJ, "multi_frame_restoration", "cam3_suspect")
OUT_AI = os.path.join(PROJ, "experimental_ai_restoration", "cam3_suspect")
OUT_COMP = os.path.join(PROJ, "comparisons", "cam3_suspect")
OUT_FINAL = os.path.join(PROJ, "final_deliverables", "cam3_suspect")

for d in [OUT_FACE, OUT_CONS, OUT_MF, OUT_AI, OUT_COMP, OUT_FINAL]:
    os.makedirs(d, exist_ok=True)

# ---------------------------------------------------------
# 1. Track suspect head (white knit hat + face) across f00526..f00554
# ---------------------------------------------------------
print("=== 1. Tracking suspect head across f00526..f00554 ===")
# Seed center from visual inspection of f00535 (full 1920x1080): white hat + face centered around (1610, 945)
def load_f(fi):
    return cv2.imread(os.path.join(IN_C3, f"cam3_01-50_01-55_f{fi:05d}.png"))

# Initialize template from bright white knit hat + head region in f00535
seed_img = load_f(535)
# Hat box in f00535: roughly x=1515..1690, y=855..1075 -> center (1605, 965)
tmpl_box = (1535, 865, 1690, 1020)
tmpl = cv2.cvtColor(seed_img[tmpl_box[1]:tmpl_box[3], tmpl_box[0]:tmpl_box[2]], cv2.COLOR_BGR2GRAY)
tw, th = tmpl.shape[1], tmpl.shape[0]
anchor_cx, anchor_cy = (tmpl_box[0] + tmpl_box[2]) / 2.0, (tmpl_box[1] + tmpl_box[3]) / 2.0

# Track forward and backward from f00535 using template matching inside search window
centers = {535: (anchor_cx, anchor_cy, 1.0)}
for direction, seq in [("fwd", range(536, 555)), ("bwd", range(534, 523, -1))]:
    prev_fi = 535
    prev_cx, prev_cy = anchor_cx, anchor_cy
    cur_tmpl = tmpl.copy()
    for fi in seq:
        im = load_f(fi)
        if im is None: continue
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        sx1 = max(1320, int(prev_cx - tw/2 - 70))
        sy1 = max(700, int(prev_cy - th/2 - 70))
        sx2 = min(1920, int(prev_cx + tw/2 + 70))
        sy2 = min(1080, int(prev_cy + th/2 + 70))
        search = g[sy1:sy2, sx1:sx2]
        if search.shape[0] < th or search.shape[1] < tw:
            break
        res = cv2.matchTemplate(search, cur_tmpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        cx = sx1 + max_loc[0] + tw / 2.0
        cy = sy1 + max_loc[1] + th / 2.0
        centers[fi] = (cx, cy, float(max_val))
        # Slowly update template only on high-confidence match (avoids drift)
        if max_val >= 0.72:
            nx1, ny1 = int(cx - tw/2), int(cy - th/2)
            nx2, ny2 = nx1 + tw, ny1 + th
            if nx1 >= 0 and ny1 >= 0 and nx2 <= 1920 and ny2 <= 1080:
                cur_tmpl = cv2.addWeighted(cur_tmpl, 0.7, g[ny1:ny2, nx1:nx2], 0.3, 0)
        prev_cx, prev_cy = cx, cy
        prev_fi = fi

# Extract fixed 280x280 head/face crop centered slightly lower (+20 px y) to include full nose/mustache/chin/collar!
CROP_SZ = 260
def crop_centered(img, cx, cy, size=CROP_SZ):
    h, w = img.shape[:2]
    x1 = int(round(cx - size/2))
    y1 = int(round(cy + 15 - size/2))
    # Clamp cleanly inside image bounds
    x1 = max(0, min(w - size, x1))
    y1 = max(0, min(h - size, y1))
    return img[y1:y1+size, x1:x1+size].copy(), (x1, y1, size, size)

def noise_sigma(gray):
    M = np.array([[1,-2,1],[-2,4,-2],[1,-2,1]], dtype=np.float32)
    cv = cv2.filter2D(gray.astype(np.float32), cv2.CV_32F, M)
    return float(np.sum(np.abs(cv[1:-1,1:-1])) * np.sqrt(0.5*np.pi) / (6.0 * (gray.shape[0]-2) * (gray.shape[1]-2)))

rows = []
tracked_crops = {}
sorted_fis = sorted(centers.keys())
for idx, fi in enumerate(sorted_fis):
    cx, cy, tcorr = centers[fi]
    if idx > 0:
        pf = sorted_fis[idx-1]
        vx = cx - centers[pf][0]
        vy = cy - centers[pf][1]
    else:
        vx, vy = 0.0, 0.0
    speed = float(np.hypot(vx, vy))
    im = load_f(fi)
    crop, box = crop_centered(im, cx, cy, CROP_SZ)
    tracked_crops[fi] = (crop, box, (vx, vy, speed))
    cv2.imwrite(os.path.join(OUT_FACE, f"cam3_f{fi:05d}_head.png"), crop)
    
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    lap = float(cv2.Laplacian(g, cv2.CV_64F).var())
    gx = cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_64F, 0, 1, ksize=3)
    ten = float(np.mean(gx**2 + gy**2))
    ns = noise_sigma(g)
    # Focus specifically on face-skin lower half (y=110..240)
    fg = g[110:240, 40:220]
    face_lap = float(cv2.Laplacian(fg, cv2.CV_64F).var())
    rows.append({
        "frame_idx": fi,
        "rel_s": round(fi/25.0, 2),
        "is_keyframe": (fi % 50 == 0),
        "cx": round(cx, 1), "cy": round(cy, 1),
        "vx_px_f": round(vx, 2), "vy_px_f": round(vy, 2), "speed_px_f": round(speed, 2),
        "track_corr": round(tcorr, 4),
        "head_lap_var": round(lap, 2),
        "face_zone_lap": round(face_lap, 2),
        "tenengrad": round(ten, 2),
        "noise_sigma": round(ns, 4),
        "box_x1": box[0], "box_y1": box[1], "box_sz": box[2],
    })

rdf = pd.DataFrame(rows)
def zn(s): return (s - s.mean()) / (s.std() + 1e-9)
rdf["rank_score"] = (0.35*zn(rdf["face_zone_lap"]) + 0.30*zn(rdf["head_lap_var"]) + 0.20*zn(rdf["tenengrad"]) - 0.15*zn(rdf["speed_px_f"])).round(4)
rdf.to_csv(os.path.join(PROJ, "quality_analysis", "cam3_suspect_face_ranking.csv"), index=False)
print(rdf.sort_values("rank_score", ascending=False).head(15).to_string(index=False))

# Build timeline contact sheet of tracked head crops (f00526..f00552, step=2)
t_fis = [fi for fi in range(526, 554, 2) if fi in tracked_crops]
cols = 7
rows_n = (len(t_fis) + cols - 1) // cols
sh = Image.new("RGB", (cols*200, rows_n*222 + 32), (12,12,12))
dr = ImageDraw.Draw(sh)
dr.text((10, 8), "CAM3 SUSPECT HEAD TRACKED TIMELINE (01:50:21.04Z - 01:50:22.08Z) — Native 260x260 Crops (Original [A])", fill=(255,230,180))
for i, fi in enumerate(t_fis):
    c_im, _, (_, _, spd) = tracked_crops[fi]
    rr, cc = divmod(i, cols)
    sh.paste(Image.fromarray(cv2.cvtColor(cv2.resize(c_im, (200, 200)), cv2.COLOR_BGR2RGB)), (cc*200, 32 + rr*222))
    kf_tag = " [I]" if fi % 50 == 0 else ""
    dr.text((cc*200+5, 32 + rr*222 + 203), f"f{fi}{kf_tag} v={spd:.1f}px/f", fill=(240,240,240))
sh.save(os.path.join(OUT_FINAL, "CAM3_SUSPECT_BEST_FRAMES_TIMELINE.png"))

# Also save full-res originals of key moments to final_deliverables/cam3_suspect/
for fi in [534, 535, 536, 540, 544, 550]:
    im = load_f(fi)
    if im is not None:
        cv2.imwrite(os.path.join(OUT_FINAL, f"cam3_full_original_f{fi:05d}.png"), im)

# ---------------------------------------------------------
# 2. Conservative Signal Processing + Directional Motion Deblur [B]
# ---------------------------------------------------------
print("=== 2. Running conservative restoration + directional motion deblur ===")
def make_gaussian_psf(size=5, sigma=0.8):
    ax = np.linspace(-(size//2), size//2, size)
    xx, yy = np.meshgrid(ax, ax)
    psf = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    return (psf / psf.sum()).astype(np.float32)

def make_motion_psf(vx, vy, shutter_frac=0.6, max_len=9):
    L = float(np.hypot(vx, vy) * shutter_frac)
    if L < 1.2:
        return make_gaussian_psf(5, 0.75), 0.0
    ksize = int(min(max_len, max(5, np.ceil(L) * 2 + 1)))
    if ksize % 2 == 0: ksize += 1
    psf = np.zeros((ksize, ksize), dtype=np.float32)
    cx = cy = ksize // 2
    ux, uy = vx / np.hypot(vx, vy), vy / np.hypot(vx, vy)
    steps = 30
    for t in np.linspace(-L/2, L/2, steps):
        x = int(round(cx + ux * t))
        y = int(round(cy + uy * t))
        if 0 <= x < ksize and 0 <= y < ksize:
            psf[y, x] += 1.0
    psf = cv2.GaussianBlur(psf, (3, 3), 0.5)
    psf /= (psf.sum() + 1e-9)
    return psf, L

def run_conservative_face(fi):
    crop, _, (vx, vy, spd) = tracked_crops[fi]
    d = os.path.join(OUT_CONS, f"f{fi:05d}")
    os.makedirs(d, exist_ok=True)
    cv2.imwrite(os.path.join(d, "00_original.png"), crop)
    # 01 Mild bilateral deblock
    s1 = cv2.bilateralFilter(crop, d=5, sigmaColor=16, sigmaSpace=16)
    cv2.imwrite(os.path.join(d, "01_deblocked_bilateral.png"), s1)
    # 02 Conservative NLM color denoise
    s2 = cv2.fastNlMeansDenoisingColored(s1, None, 4, 5, 7, 15)
    cv2.imwrite(os.path.join(d, "02_denoised_nlm.png"), s2)
    # 03 Gentle shadow lift & LAB CLAHE (clipLimit=1.8)
    lab = cv2.cvtColor(s2, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(4, 4))
    l2 = clahe.apply(l)
    s3 = cv2.cvtColor(cv2.merge([l2, a, b]), cv2.COLOR_LAB2BGR)
    cv2.imwrite(os.path.join(d, "03_exposure_clahe_lab.png"), s3)
    # 04 Do NOT infer exposure blur from inter-frame head velocity.
    # Frame-to-frame displacement is not the within-exposure motion path.
    # Keep the conservative result as the default; evaluate deconvolution
    # only in a separate experiment with an independently justified PSF.
    lf = np.clip(l2.astype(np.float32) / 255.0, 1e-4, 1.0)
    s4 = s3.copy()
    mlen = None
    cv2.imwrite(os.path.join(d, "04_motion_rl_skipped_no_valid_exposure_psf.png"), s4)
    # 05 Isotropic RL blend remains an experimental Gaussian-PSF variant only;
    # it is not treated as a physically estimated camera blur model.
    gpsf = make_gaussian_psf(5, 0.8)
    grl = richardson_lucy(lf, gpsf, num_iter=6, clip=True)
    l5 = np.clip((0.5 * grl + 0.5 * lf) * 255.0, 0, 255).astype(np.uint8)
    s5 = cv2.cvtColor(cv2.merge([l5, a, b]), cv2.COLOR_LAB2BGR)
    cv2.imwrite(os.path.join(d, "05_isotropic_rl_blend.png"), s5)
    # 06 Mild USM + Lanczos 2x
    blur = cv2.GaussianBlur(s4, (0, 0), 1.0)
    usm = cv2.addWeighted(s4, 1.20, blur, -0.20, 0)
    s6 = cv2.resize(usm, (crop.shape[1]*2, crop.shape[0]*2), interpolation=cv2.INTER_LANCZOS4)
    cv2.imwrite(os.path.join(d, "06_conservative_final_lanczos2x.png"), s6)
    return {"orig": crop, "deblock": s1, "nlm": s2, "clahe": s3, "motion_rl": s4, "iso_rl": s5, "final_1x": usm, "final_2x": s6, "motion_psf_len": mlen, "motion_rl_status": "skipped: no independently validated exposure-time PSF"}

cons_res = {}
for fi in [534, 535, 536, 538, 540, 542, 550]:
    if fi in tracked_crops:
        cons_res[fi] = run_conservative_face(fi)

# ---------------------------------------------------------
# 3. Pose-Aware Multi-Frame Reconstruction [B]
# ---------------------------------------------------------
print("=== 3. Running pose-aware multi-frame fusion ===")
def mf_head_fuse(anchor_fi, frame_ids, out_tag, corr_thresh=0.80):
    d = os.path.join(OUT_MF, out_tag)
    os.makedirs(d, exist_ok=True)
    ref_crop = tracked_crops[anchor_fi][0]
    h, w = ref_crop.shape[:2]
    ref_gray = cv2.cvtColor(ref_crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    aligned = [ref_crop.astype(np.float32)]
    shifts = [{"frame_idx": anchor_fi, "dx": 0.0, "dy": 0.0, "ecc_corr": 1.0, "accepted": True}]
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-4)
    
    for fi in frame_ids:
        if fi == anchor_fi or fi not in tracked_crops: continue
        crop = tracked_crops[fi][0]
        g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
        warp = np.eye(2, 3, dtype=np.float32)
        try:
            cc, warp = cv2.findTransformECC(ref_gray, g, warp, cv2.MOTION_TRANSLATION, criteria)
            dx, dy = float(warp[0, 2]), float(warp[1, 2])
            ok = (cc >= corr_thresh) and (abs(dx) < 35.0) and (abs(dy) < 35.0)
            if ok:
                warped = cv2.warpAffine(crop.astype(np.float32), warp, (w, h),
                                        flags=cv2.INTER_CUBIC + cv2.WARP_INVERSE_MAP,
                                        borderMode=cv2.BORDER_REPLICATE)
                aligned.append(warped)
            shifts.append({"frame_idx": fi, "dx": round(dx, 3), "dy": round(dy, 3), "ecc_corr": round(float(cc), 5), "accepted": bool(ok)})
        except Exception as e:
            shifts.append({"frame_idx": fi, "dx": None, "dy": None, "ecc_corr": 0.0, "accepted": False, "error": str(e)})
    
    stack = np.stack(aligned, axis=0)
    med = np.clip(np.median(stack, axis=0), 0, 255).astype(np.uint8)
    if len(stack) >= 5:
        ss = np.sort(stack, axis=0)
        tmean = np.clip(ss[1:-1].mean(axis=0), 0, 255).astype(np.uint8)
    else:
        tmean = np.clip(stack.mean(axis=0), 0, 255).astype(np.uint8)
    
    # 2x Shift-and-add on Lanczos grid
    acc = np.zeros((h*2, w*2, 3), dtype=np.float32)
    wsum = np.zeros((h*2, w*2, 1), dtype=np.float32)
    for sh in shifts:
        if not sh["accepted"]: continue
        crop = tracked_crops[sh["frame_idx"]][0]
        up = cv2.resize(crop.astype(np.float32), (w*2, h*2), interpolation=cv2.INTER_CUBIC)
        M = np.array([[1.0, 0.0, -sh["dx"]*2.0], [0.0, 1.0, -sh["dy"]*2.0]], dtype=np.float32)
        up_w = cv2.warpAffine(up, M, (w*2, h*2), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        wt = max(0.1, sh["ecc_corr"])
        acc += up_w * wt
        wsum += wt
    sr2x = np.clip(acc / np.maximum(wsum, 1e-6), 0, 255).astype(np.uint8)
    # Mild RL on SR2x luminance
    lab = cv2.cvtColor(sr2x, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    lf = np.clip(l.astype(np.float32)/255.0, 1e-4, 1.0)
    rl = richardson_lucy(lf, make_gaussian_psf(5, 0.75), num_iter=5, clip=True)
    l_out = np.clip((0.45*rl + 0.55*lf)*255.0, 0, 255).astype(np.uint8)
    sr2x_rl = cv2.cvtColor(cv2.merge([l_out, a, b]), cv2.COLOR_LAB2BGR)
    
    n_orig = noise_sigma(cv2.cvtColor(ref_crop, cv2.COLOR_BGR2GRAY))
    n_med = noise_sigma(cv2.cvtColor(med, cv2.COLOR_BGR2GRAY))
    n_tm = noise_sigma(cv2.cvtColor(tmean, cv2.COLOR_BGR2GRAY))
    man = {
        "tag": out_tag, "anchor_frame": anchor_fi,
        "total_candidates": len(frame_ids),
        "accepted": sum(1 for x in shifts if x["accepted"]),
        "rejected": sum(1 for x in shifts if not x["accepted"]),
        "noise_orig": round(n_orig, 4), "noise_median": round(n_med, 4), "noise_tmean": round(n_tm, 4),
        "frames": shifts,
    }
    cv2.imwrite(os.path.join(d, "mf_00_anchor.png"), ref_crop)
    cv2.imwrite(os.path.join(d, "mf_01_temporal_median.png"), med)
    cv2.imwrite(os.path.join(d, "mf_02_trimmed_mean.png"), tmean)
    cv2.imwrite(os.path.join(d, "mf_03_shift_and_add_2x.png"), sr2x)
    cv2.imwrite(os.path.join(d, "mf_04_shift_and_add_2x_rl.png"), sr2x_rl)
    with open(os.path.join(d, "multi_frame_manifest.json"), "w") as f:
        json.dump(man, f, indent=2)
    print(f"  {out_tag}: acc={man['accepted']}/{man['total_candidates']} noise {n_orig:.3f}->{n_tm:.3f}")
    return {"anchor": ref_crop, "median": med, "tmean": tmean, "sr2x": sr2x, "sr2x_rl": sr2x_rl, "manifest": man}

mf_A = mf_head_fuse(535, list(range(531, 540)), "subwinA_f531_539_nose_ear_hand", corr_thresh=0.80)
mf_B = mf_head_fuse(542, list(range(538, 547)), "subwinB_f538_546_sliding_hand", corr_thresh=0.80)

# ---------------------------------------------------------
# 4. Experimental AI Restoration [C - STRICTLY LABELED]
# ---------------------------------------------------------
print("=== 4. Running AI restoration models on REAL suspect crops ===")
opts = ort.SessionOptions()
opts.intra_op_num_threads = 4
sess_span = ort.InferenceSession(os.path.join(MODELS, "span_kendata_x4.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
sess_esr = ort.InferenceSession(os.path.join(MODELS, "real_esrgan_x2.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
sess_gfp = ort.InferenceSession(os.path.join(MODELS, "gfpgan_1.4.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
sess_cf = ort.InferenceSession(os.path.join(MODELS, "codeformer.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
sess_rf = ort.InferenceSession(os.path.join(MODELS, "restoreformer_plus_plus.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])

def stamp_ai(img_bgr, text):
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    im = Image.fromarray(rgb)
    hs = max(28, int(im.height * 0.08))
    cv = Image.new("RGB", (im.width, im.height + hs), (130, 15, 15))
    cv.paste(im, (0, 0))
    dr = ImageDraw.Draw(cv)
    dr.text((8, im.height + max(6, (hs - 12)//2)), text, fill=(255, 240, 220))
    return cv2.cvtColor(np.array(cv), cv2.COLOR_RGB2BGR)

def run_sr(sess, bgr):
    nh, nw = (bgr.shape[0]//2)*2, (bgr.shape[1]//2)*2
    bgr = bgr[:nh, :nw]
    inp = np.transpose(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)/255.0, (2,0,1))[None,...]
    t0 = time.perf_counter()
    out = sess.run(None, {"input": inp})[0][0]
    dt = time.perf_counter() - t0
    return cv2.cvtColor(np.clip(np.transpose(out,(1,2,0))*255.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR), round(dt, 3)

def run_face(sess, bgr, cw=None):
    rs = cv2.resize(bgr, (512, 512), interpolation=cv2.INTER_CUBIC)
    rgb = cv2.cvtColor(rs, cv2.COLOR_BGR2RGB).astype(np.float32)/255.0
    inp = np.transpose((rgb - 0.5)/0.5, (2,0,1))[None,...]
    feed = {"input": inp}
    if cw is not None: feed["weight"] = np.array(cw, dtype=np.float64)
    t0 = time.perf_counter()
    out = sess.run(None, feed)[0][0]
    dt = time.perf_counter() - t0
    return cv2.cvtColor(np.clip((np.transpose(out,(1,2,0))*0.5+0.5)*255.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR), round(dt, 3)

ai_log = []
ai_out = {}
for tag, src in [("subwinA_f535", mf_A["tmean"]), ("subwinB_f542", mf_B["tmean"])]:
    d_lab = os.path.join(OUT_AI, tag)
    d_raw = os.path.join(d_lab, "raw_unwatermarked")
    os.makedirs(d_raw, exist_ok=True)
    ai_out[tag] = {}
    for mname, fn_run, risk in [
        ("span_x4", lambda: run_sr(sess_span, src), "4x neural edge synthesis"),
        ("real_esrgan_x2", lambda: run_sr(sess_esr, cv2.resize(src, (200, 200), interpolation=cv2.INTER_AREA)), "GAN texture smoothing/invention"),
        ("gfpgan_1.4", lambda: run_face(sess_gfp, src), "HIGH: StyleGAN face prior may hallucinate occluded eyes/skin/brow"),
        ("codeformer_w0.5", lambda: run_face(sess_cf, src, 0.5), "HIGH: Heavy codebook hallucination under occlusion"),
        ("codeformer_w0.75", lambda: run_face(sess_cf, src, 0.75), "MOD-HIGH: Blended codebook prior"),
        ("codeformer_w0.9", lambda: run_face(sess_cf, src, 0.9), "MODERATE: High-fidelity codebook prior"),
        ("restoreformer_pp", lambda: run_face(sess_rf, src), "HIGH: Independent dictionary/transformer hallucination"),
    ]:
        im_out, dt = fn_run()
        cv2.imwrite(os.path.join(d_raw, f"{mname}.png"), im_out)
        cv2.imwrite(os.path.join(d_lab, f"{mname}_STAMPED.png"), stamp_ai(im_out, f"AI-ESTIMATED ({mname}) | NOT VERIFIED ORIGINAL DETAIL"))
        ai_out[tag][mname] = im_out
        ai_log.append({"target": tag, "model": mname, "infer_s": dt, "out_shape": list(im_out.shape), "risk": risk})
        print(f"  {tag} / {mname}: {dt}s")

with open(os.path.join(OUT_AI, "ai_provenance_log.json"), "w") as f:
    json.dump(ai_log, f, indent=2)

# ---------------------------------------------------------
# 5. Validation Metrics & Spatial Inter-Model Disagreement Heatmap
# ---------------------------------------------------------
print("=== 5. Computing scientific validation & divergence heatmap ===")
def edge_corr(a_bgr, b_bgr):
    ga = cv2.cvtColor(a_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gb = cv2.cvtColor(b_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ma = np.hypot(cv2.Sobel(ga, cv2.CV_32F, 1, 0), cv2.Sobel(ga, cv2.CV_32F, 0, 1)).ravel()
    mb = np.hypot(cv2.Sobel(gb, cv2.CV_32F, 1, 0), cv2.Sobel(gb, cv2.CV_32F, 0, 1)).ravel()
    if ma.std()<1e-6 or mb.std()<1e-6: return 0.0
    return float(np.corrcoef(ma, mb)[0,1])

def eval_pair(orig, proc, tag, method):
    h, w = orig.shape[:2]
    pb = cv2.resize(proc, (w, h), interpolation=cv2.INTER_AREA) if proc.shape[:2] != (h, w) else proc
    return {
        "target": tag, "method": method,
        "ssim_vs_orig": round(float(ssim(orig, pb, channel_axis=2)), 4),
        "psnr_db": round(float(psnr(orig, pb)), 2),
        "rmse": round(float(np.sqrt(np.mean((orig.astype(np.float32)-pb.astype(np.float32))**2))), 2),
        "edge_corr": round(edge_corr(orig, pb), 4),
        "sharp_ratio": round(float(cv2.Laplacian(cv2.cvtColor(pb, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()) /
                             max(float(cv2.Laplacian(cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()), 1e-6), 3),
    }

val_rows = []
div_out = {}
heatmaps = {}
for tag, anchor_fi, mf_obj in [("subwinA_f535", 535, mf_A), ("subwinB_f542", 542, mf_B)]:
    orig = tracked_crops[anchor_fi][0]
    val_rows.append(eval_pair(orig, cons_res[anchor_fi]["nlm"], tag, "cons_02_nlm"))
    val_rows.append(eval_pair(orig, cons_res[anchor_fi]["motion_rl"], tag, "cons_04_motion_rl"))
    val_rows.append(eval_pair(orig, cons_res[anchor_fi]["final_1x"], tag, "cons_06_conservative_final"))
    val_rows.append(eval_pair(orig, mf_obj["median"], tag, "mf_01_temporal_median"))
    val_rows.append(eval_pair(orig, mf_obj["tmean"], tag, "mf_02_trimmed_mean"))
    val_rows.append(eval_pair(orig, mf_obj["sr2x_rl"], tag, "mf_04_shift_and_add_2x_rl"))
    for mk in ["span_x4", "real_esrgan_x2", "gfpgan_1.4", "codeformer_w0.5", "codeformer_w0.75", "codeformer_w0.9", "restoreformer_pp"]:
        val_rows.append(eval_pair(orig, ai_out[tag][mk], tag, f"ai_{mk}"))
    
    # Inter-model divergence among 3 independent face architectures!
    f_stack = np.stack([
        ai_out[tag]["gfpgan_1.4"].astype(np.float32),
        ai_out[tag]["codeformer_w0.75"].astype(np.float32),
        ai_out[tag]["restoreformer_pp"].astype(np.float32),
    ], axis=0)
    # Per-pixel RGB std across the 3 models (high std = hallucinated / unreliable!)
    std_map = np.mean(np.std(f_stack, axis=0), axis=2)  # (512, 512)
    norm_std = np.clip(std_map / 35.0, 0, 1)
    hm_bgr = cv2.applyColorMap((norm_std * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    cv2.imwrite(os.path.join(OUT_COMP, f"{tag}_inter_model_disagreement_heatmap.png"), hm_bgr)
    heatmaps[tag] = hm_bgr
    
    # Pairwise matrix
    pairs = {}
    mlist = ["gfpgan_1.4", "codeformer_w0.5", "codeformer_w0.75", "codeformer_w0.9", "restoreformer_pp"]
    for i in range(len(mlist)):
        for j in range(i+1, len(mlist)):
            a, b = ai_out[tag][mlist[i]], ai_out[tag][mlist[j]]
            pairs[f"{mlist[i]}_vs_{mlist[j]}"] = {
                "ssim": round(float(ssim(a, b, channel_axis=2)), 4),
                "psnr_db": round(float(psnr(a, b)), 2),
                "edge_corr": round(edge_corr(a, b), 4),
            }
    div_out[tag] = {"mean_3model_pixel_std": round(float(std_map.mean()), 2), "max_3model_pixel_std": round(float(std_map.max()), 2), "pairs": pairs}

vdf = pd.DataFrame(val_rows)
vdf.to_csv(os.path.join(OUT_COMP, "cam3_suspect_validation_metrics.csv"), index=False)
with open(os.path.join(OUT_COMP, "cam3_suspect_inter_model_divergence.json"), "w") as f:
    json.dump(div_out, f, indent=2)

# ---------------------------------------------------------
# 6. Build Master Comparison Contact Sheet & Incident Storyboard
# ---------------------------------------------------------
print("=== 6. Building master deliverable sheets ===")
def tile(bgr, lbl, sz=(280, 280), bg=(30,30,30)):
    rgb = cv2.cvtColor(cv2.resize(bgr, sz, interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)
    c = Image.new("RGB", (sz[0], sz[1]+26), bg)
    c.paste(Image.fromarray(rgb), (0, 26))
    ImageDraw.Draw(c).text((6, 6), lbl, fill=(245,245,245))
    return c

# Master 2-row x 5-col comparison sheet per sub-window (10 tiles each)
for tag, anchor_fi, mf_obj in [("subwinA_f535", 535, mf_A), ("subwinB_f542", 542, mf_B)]:
    panels = [
        (tracked_crops[anchor_fi][0], f"Original f{anchor_fi} [A]", (25,75,25)),
        (cons_res[anchor_fi]["nlm"], "Cons: NLM Denoise [B]", (25,60,100)),
        (cons_res[anchor_fi]["motion_rl"], "Cons: Motion-RL Deblur [B]", (25,60,100)),
        (mf_obj["tmean"], "MF 9f Trimmed Mean [B]", (25,90,90)),
        (mf_obj["sr2x_rl"], "MF 9f Shift+Add 2x [B]", (25,90,90)),
        (ai_out[tag]["real_esrgan_x2"], "AI: Real-ESRGAN x2 [C]", (130,25,25)),
        (ai_out[tag]["span_x4"], "AI: SPAN x4 [C]", (130,25,25)),
        (ai_out[tag]["gfpgan_1.4"], "AI: GFPGAN v1.4 [C-EST]", (155,15,15)),
        (ai_out[tag]["codeformer_w0.75"], "AI: CodeFormer w=0.75 [C]", (155,15,15)),
        (heatmaps[tag], "3-Model Disagreement Map", (90,30,110)),
    ]
    sh = Image.new("RGB", (5*280, 2*306 + 38), (12,12,12))
    ImageDraw.Draw(sh).text((12, 11), f"CAM3 REAL SUSPECT ({tag}) — Source [A] | Signal-Processed [B] | AI-ESTIMATED / NOT VERIFIED ORIGINAL [C]", fill=(255,230,180))
    for i, (im, lb, bg) in enumerate(panels):
        rr, cc = divmod(i, 5)
        sh.paste(tile(im, lb, (280, 280), bg), (cc*280, 38 + rr*306))
    sh.save(os.path.join(OUT_FINAL, f"CAM3_SUSPECT_MASTER_SHEET_{tag}.png"))

# Also make a 4-model face-AI comparison specifically focusing on RestoreFormer++ vs GFPGAN vs CodeFormer w0.5/w0.9 vs Original
face_cmp = Image.new("RGB", (6*240, 266 + 34), (12,12,12))
ImageDraw.Draw(face_cmp).text((10, 9), "SUBWINA (f535) — Blind Face-Model Prior Comparison (ALL AI COLUMNS ARE ESTIMATED / NOT VERIFIED ORIGINAL)", fill=(255,200,200))
fc_items = [
    (mf_A["tmean"], "Source: MF 9f [B]", (25,85,85)),
    (ai_out["subwinA_f535"]["gfpgan_1.4"], "GFPGAN v1.4 [C]", (145,15,15)),
    (ai_out["subwinA_f535"]["codeformer_w0.5"], "CodeFormer w=0.5 [C]", (145,15,15)),
    (ai_out["subwinA_f535"]["codeformer_w0.9"], "CodeFormer w=0.9 [C]", (145,15,15)),
    (ai_out["subwinA_f535"]["restoreformer_pp"], "RestoreFormer++ [C]", (145,15,15)),
    (heatmaps["subwinA_f535"], "Disagreement Heatmap", (90,30,110)),
]
for i, (im, lb, bg) in enumerate(fc_items):
    face_cmp.paste(tile(im, lb, (240, 240), bg), (i*240, 34))
face_cmp.save(os.path.join(OUT_FINAL, "CAM3_SUSPECT_FACE_AI_DIVERGENCE.png"))

print("\n=== VALIDATION METRICS ===")
print(vdf.to_string(index=False))
print("\n=== INTER-MODEL DIVERGENCE SUMMARY ===")
print(json.dumps(div_out, indent=2))
print("DONE CAM3 SUSPECT RESTORATION PIPELINE!")
