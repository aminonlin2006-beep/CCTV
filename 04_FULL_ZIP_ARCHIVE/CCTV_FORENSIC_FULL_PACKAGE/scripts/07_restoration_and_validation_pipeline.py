import os, json, time, av, cv2, numpy as np, pandas as pd
import onnxruntime as ort
from scipy.signal import convolve2d
from skimage.restoration import richardson_lucy
from skimage.metrics import structural_similarity as ssim, peak_signal_noise_ratio as psnr
from PIL import Image, ImageDraw, ImageFont

PROJ = "/home/antigravity/CCTV_FORENSIC_PROJECT"
ORIG = os.path.join(PROJ, "originals")
MODELS = os.path.join(PROJ, "models")
OUT_CONS = os.path.join(PROJ, "conservative_restoration")
OUT_MF = os.path.join(PROJ, "multi_frame_restoration")
OUT_AI = os.path.join(PROJ, "experimental_ai_restoration")
OUT_COMP = os.path.join(PROJ, "comparisons")
OUT_FINAL = os.path.join(PROJ, "final_deliverables")
OUT_BEST = os.path.join(PROJ, "extracted_frames", "camera_01", "selected_sequences", "seqBest_f1900")
OUT_HAZY = os.path.join(PROJ, "extracted_frames", "camera_01", "selected_sequences", "seqC_hazy_01-53-00")

for d in [OUT_CONS, OUT_MF, OUT_AI, OUT_COMP, OUT_FINAL, OUT_BEST]:
    os.makedirs(d, exist_ok=True)

rois = json.load(open(os.path.join(PROJ, "quality_analysis", "roi_definitions.json")))

# ---------------------------------------------------------
# 1. Extract top-ranked sequence: cam1_01-50_01-55.dav f1900..f1924 (25 frames)
# ---------------------------------------------------------
print("=== Extracting top-quality sequence f1900..f1924 ===")
c = av.open(os.path.join(ORIG, "cam1_01-50_01-55.dav"))
s = c.streams.video[0]
best_frames = []
for fidx, frame in enumerate(c.decode(s)):
    if 1900 <= fidx < 1925:
        img = frame.to_ndarray(format="bgr24")
        cv2.imwrite(os.path.join(OUT_BEST, f"cam1_01-50_01-55_f{fidx:05d}.png"), img)
        best_frames.append((fidx, img))
    if fidx >= 1925:
        break
c.close()

# Load hazy sequence f4500..f4514 (15 frames)
hazy_frames = []
for fidx in range(4500, 4515):
    p = os.path.join(OUT_HAZY, f"cam1_01-50_01-55_f{fidx:05d}.png")
    if os.path.exists(p):
        hazy_frames.append((fidx, cv2.imread(p)))

# Reference clear frame = f1900 (Laplacian 476.32, #1 overall quality_score 1.8833)
ref_fidx, ref_full = best_frames[0]
hazy_fidx, hazy_full = hazy_frames[0]

# Save full-frame reference & hazy originals in final_deliverables/
cv2.imwrite(os.path.join(OUT_FINAL, "original_best_cam1_f01900.png"), ref_full)
cv2.imwrite(os.path.join(OUT_FINAL, "original_hazy_cam1_f04500.png"), hazy_full)

# ---------------------------------------------------------
# 2. Conservative Restoration Functions
# ---------------------------------------------------------
def dehaze_dcp(img_bgr, omega=0.72, t0=0.22, patch=15):
    # Dark Channel Prior dehazing (gentle omega to avoid halos/clipping)
    I = img_bgr.astype(np.float32) / 255.0
    dark = np.min(I, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch, patch))
    dark_er = cv2.erode(dark, kernel)
    # Atmospheric light A = mean of top 0.1% brightest pixels in dark channel
    flat = dark_er.ravel()
    k = max(1, int(0.001 * flat.size))
    idx = np.argpartition(flat, -k)[-k:]
    A = np.max(I.reshape(-1, 3)[idx], axis=0)
    A = np.clip(A, 0.55, 0.98)
    norm_I = I / A.reshape(1, 1, 3)
    t_est = 1.0 - omega * cv2.erode(np.min(norm_I, axis=2), kernel)
    # Smooth transmission via bilateral/guided approximation
    t_smooth = cv2.GaussianBlur(t_est, (21, 21), 7.0)
    t = np.clip(t_smooth, t0, 1.0)[:, :, None]
    J = (I - A.reshape(1, 1, 3)) / t + A.reshape(1, 1, 3)
    return np.clip(J * 255.0, 0, 255).astype(np.uint8)

def make_gaussian_psf(size=5, sigma=0.85):
    ax = np.linspace(-(size//2), size//2, size)
    xx, yy = np.meshgrid(ax, ax)
    psf = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    return (psf / psf.sum()).astype(np.float32)

def conservative_pipeline(crop_bgr, roi_name, omega=0.60):
    d = os.path.join(OUT_CONS, roi_name)
    os.makedirs(d, exist_ok=True)
    # 00 Original
    cv2.imwrite(os.path.join(d, "00_original.png"), crop_bgr)
    # 01 Soft DCP Dehaze
    s1 = dehaze_dcp(crop_bgr, omega=omega, t0=0.28, patch=max(7, min(15, min(crop_bgr.shape[:2])//10 | 1)))
    cv2.imwrite(os.path.join(d, "01_dehazed_dcp.png"), s1)
    # 02 Edge-preserving deblock (gentle bilateral)
    s2 = cv2.bilateralFilter(s1, d=5, sigmaColor=18, sigmaSpace=18)
    cv2.imwrite(os.path.join(d, "02_deblocked_bilateral.png"), s2)
    # 03 Non-Local Means denoise (conservative h=4)
    s3 = cv2.fastNlMeansDenoisingColored(s2, None, 4, 4, 7, 15)
    cv2.imwrite(os.path.join(d, "03_denoised_nlm.png"), s3)
    # 04 Adaptive contrast CLAHE on L channel (gentle clipLimit=1.8)
    lab = cv2.cvtColor(s3, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(4, 4))
    l2 = clahe.apply(l)
    s4 = cv2.cvtColor(cv2.merge([l2, a, b]), cv2.COLOR_LAB2BGR)
    cv2.imwrite(os.path.join(d, "04_clahe_lab.png"), s4)
    # 05 Mild Richardson-Lucy deconvolution on luminance (6 iters, sigma=0.8)
    psf = make_gaussian_psf(5, 0.8)
    lab4 = cv2.cvtColor(s4, cv2.COLOR_BGR2LAB)
    l4, a4, b4 = cv2.split(lab4)
    lf = np.clip(l4.astype(np.float32) / 255.0, 1e-4, 1.0)
    rl = richardson_lucy(lf, psf, num_iter=6, clip=True)
    # Blend 50% RL + 50% s4 luminance to suppress ringing completely
    l5 = np.clip((0.5 * rl + 0.5 * lf) * 255.0, 0, 255).astype(np.uint8)
    s5 = cv2.cvtColor(cv2.merge([l5, a4, b4]), cv2.COLOR_LAB2BGR)
    cv2.imwrite(os.path.join(d, "05_richardson_lucy_blend.png"), s5)
    # 06 Mild unsharp mask + Lanczos 2x upscale
    blur = cv2.GaussianBlur(s5, (0, 0), 1.0)
    usm = cv2.addWeighted(s5, 1.25, blur, -0.25, 0)
    s6 = cv2.resize(usm, (crop_bgr.shape[1]*2, crop_bgr.shape[0]*2), interpolation=cv2.INTER_LANCZOS4)
    cv2.imwrite(os.path.join(d, "06_conservative_final_lanczos2x.png"), s6)
    return {
        "original": crop_bgr, "dehazed": s1, "deblocked": s2, "denoised": s3,
        "clahe": s4, "rl": s5, "final_1x": usm, "final_2x": s6
    }

print("=== Running conservative pipeline on full frame (hazy f4500) + all 5 ROIs (best f1900) ===")
# Also dehaze full hazy frame f4500 to demonstrate scene-wide veil suppression!
hazy_full_cons = dehaze_dcp(hazy_full, omega=0.78, t0=0.20, patch=15)
cv2.imwrite(os.path.join(OUT_CONS, "full_frame_hazy_f04500_dehazed.png"), hazy_full_cons)
clear_full_cons = dehaze_dcp(ref_full, omega=0.55, t0=0.28, patch=15)
cv2.imwrite(os.path.join(OUT_CONS, "full_frame_best_f01900_dehazed.png"), clear_full_cons)

cons_results = {}
for name, (x, y, w, h) in rois.items():
    crop = ref_full[y:y+h, x:x+w]
    cons_results[name] = conservative_pipeline(crop, name, omega=0.55)
# Also run conservative pipeline on hazy gate_alcove (f4500)
gx, gy, gw, gh = rois["gate_alcove"]
cons_results["gate_alcove_hazy_f4500"] = conservative_pipeline(hazy_full[gy:gy+gh, gx:gx+gw], "gate_alcove_hazy_f4500", omega=0.78)

# ---------------------------------------------------------
# 3. Multi-Frame Reconstruction (ECC alignment + outlier rejection + temporal fusion + 2x Shift-and-Add SR)
# ---------------------------------------------------------
print("=== Running multi-frame reconstruction ===")
def multiframe_reconstruct(frame_list, roi_box, out_tag, corr_thresh=0.90):
    d = os.path.join(OUT_MF, out_tag)
    os.makedirs(d, exist_ok=True)
    x, y, w, h = roi_box
    ref_id, ref_im = frame_list[0]
    ref_crop = ref_im[y:y+h, x:x+w]
    ref_gray = cv2.cvtColor(ref_crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    
    aligned = [ref_crop.astype(np.float32)]
    shifts = [{"frame_idx": ref_id, "dx": 0.0, "dy": 0.0, "ecc_corr": 1.0, "accepted": True}]
    
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-4)
    for fidx, fim in frame_list[1:]:
        crop = fim[y:y+h, x:x+w]
        g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
        warp = np.eye(2, 3, dtype=np.float32)
        try:
            cc, warp = cv2.findTransformECC(ref_gray, g, warp, cv2.MOTION_TRANSLATION, criteria)
            dx, dy = float(warp[0, 2]), float(warp[1, 2])
            ok = (cc >= corr_thresh) and (abs(dx) < 8.0) and (abs(dy) < 8.0)
            if ok:
                warped = cv2.warpAffine(crop.astype(np.float32), warp, (w, h),
                                        flags=cv2.INTER_CUBIC + cv2.WARP_INVERSE_MAP,
                                        borderMode=cv2.BORDER_REPLICATE)
                aligned.append(warped)
            shifts.append({"frame_idx": fidx, "dx": round(dx, 4), "dy": round(dy, 4), "ecc_corr": round(float(cc), 5), "accepted": bool(ok)})
        except Exception as e:
            shifts.append({"frame_idx": fidx, "dx": None, "dy": None, "ecc_corr": 0.0, "accepted": False, "error": str(e)})
    
    stack = np.stack(aligned, axis=0)  # (N, H, W, 3)
    # 1. Temporal median (rejects transient noise & HEVC flicker!)
    med = np.clip(np.median(stack, axis=0), 0, 255).astype(np.uint8)
    # 2. Temporal mean (trimmed: drop min and max per pixel if N >= 5)
    if len(stack) >= 5:
        s_sorted = np.sort(stack, axis=0)
        tmean = np.clip(s_sorted[1:-1].mean(axis=0), 0, 255).astype(np.uint8)
    else:
        tmean = np.clip(stack.mean(axis=0), 0, 255).astype(np.uint8)
    
    # 3. 2x Shift-and-Add Super-Resolution on Lanczos 2x grid (weighted accumulation)
    acc = np.zeros((h*2, w*2, 3), dtype=np.float32)
    wsum = np.zeros((h*2, w*2, 1), dtype=np.float32)
    accepted_shifts = [s for s in shifts if s["accepted"]]
    for (fidx, fim), sh in zip(frame_list, shifts):
        if not sh["accepted"]:
            continue
        crop = fim[y:y+h, x:x+w]
        up = cv2.resize(crop.astype(np.float32), (w*2, h*2), interpolation=cv2.INTER_CUBIC)
        M = np.array([[1.0, 0.0, -sh["dx"]*2.0], [0.0, 1.0, -sh["dy"]*2.0]], dtype=np.float32)
        up_w = cv2.warpAffine(up, M, (w*2, h*2), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        wt = max(0.1, sh["ecc_corr"])
        acc += up_w * wt
        wsum += wt
    sr2x = np.clip(acc / np.maximum(wsum, 1e-6), 0, 255).astype(np.uint8)
    # Mild RL sharpening on luminance of SR2x
    psf = make_gaussian_psf(5, 0.75)
    lab = cv2.cvtColor(sr2x, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    lf = np.clip(l.astype(np.float32)/255.0, 1e-4, 1.0)
    rl = richardson_lucy(lf, psf, num_iter=5, clip=True)
    l_out = np.clip((0.45*rl + 0.55*lf)*255.0, 0, 255).astype(np.uint8)
    sr2x_sharp = cv2.cvtColor(cv2.merge([l_out, a, b]), cv2.COLOR_LAB2BGR)
    
    # Measure noise reduction vs single reference frame
    def n_sig(im):
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
        M = np.array([[1,-2,1],[-2,4,-2],[1,-2,1]], dtype=np.float32)
        cv = cv2.filter2D(g, cv2.CV_32F, M)
        return float(np.sum(np.abs(cv[1:-1,1:-1]))*np.sqrt(0.5*np.pi)/(6.0*(g.shape[0]-2)*(g.shape[1]-2)))
    
    manifest = {
        "roi": out_tag,
        "box": list(roi_box),
        "total_input_frames": len(frame_list),
        "accepted_frames": len(accepted_shifts),
        "rejected_frames": len(frame_list) - len(accepted_shifts),
        "single_frame_noise_sigma": round(n_sig(ref_crop), 4),
        "median_noise_sigma": round(n_sig(med), 4),
        "trimmed_mean_noise_sigma": round(n_sig(tmean), 4),
        "frames": shifts,
    }
    cv2.imwrite(os.path.join(d, "mf_00_reference.png"), ref_crop)
    cv2.imwrite(os.path.join(d, "mf_01_temporal_median.png"), med)
    cv2.imwrite(os.path.join(d, "mf_02_trimmed_mean.png"), tmean)
    cv2.imwrite(os.path.join(d, "mf_03_shift_and_add_2x.png"), sr2x)
    cv2.imwrite(os.path.join(d, "mf_04_shift_and_add_2x_rl.png"), sr2x_sharp)
    with open(os.path.join(d, "multi_frame_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    return {"ref": ref_crop, "median": med, "tmean": tmean, "sr2x": sr2x, "sr2x_rl": sr2x_sharp, "manifest": manifest}

mf_results = {}
for name in ["gate_alcove", "door_stoop_shoes", "tree_camera", "left_yard_chairs", "gate_yunet_fp"]:
    mf_results[name] = multiframe_reconstruct(best_frames[:15], rois[name], f"best_f1900_{name}")
mf_results["hazy_f4500_gate_alcove"] = multiframe_reconstruct(hazy_frames[:15], rois["gate_alcove"], "hazy_f4500_gate_alcove", corr_thresh=0.80)

# ---------------------------------------------------------
# 4. Experimental AI Restoration (STRICTLY SEPARATED + STAMPED)
# ---------------------------------------------------------
print("=== Running experimental AI ONNX restoration models ===")
opts = ort.SessionOptions()
opts.intra_op_num_threads = 4

def stamp_ai(img_bgr, text="AI-ESTIMATED / NOT VERIFIED ORIGINAL DETAIL"):
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    im = Image.fromarray(rgb)
    # Add dark footer strip so we don't occlude image pixels while making label unmistakable!
    h_strip = max(24, int(im.height * 0.08))
    canvas = Image.new("RGB", (im.width, im.height + h_strip), (120, 15, 15))
    canvas.paste(im, (0, 0))
    dr = ImageDraw.Draw(canvas)
    dr.text((8, im.height + max(4, (h_strip - 12)//2)), text, fill=(255, 240, 220))
    return cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)

def run_sr_onnx(sess, img_bgr):
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    inp = np.transpose(rgb, (2, 0, 1))[None, ...]
    t0 = time.perf_counter()
    out = sess.run(None, {"input": inp})[0][0]
    dt = time.perf_counter() - t0
    out_rgb = np.clip(np.transpose(out, (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR), round(dt, 3)

def run_face_onnx(sess, img_bgr, codeformer_w=None):
    # Resize ROI to 512x512 RGB normalized [-1, 1]
    resized = cv2.resize(img_bgr, (512, 512), interpolation=cv2.INTER_CUBIC)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    inp = ((rgb - 0.5) / 0.5)
    inp = np.transpose(inp, (2, 0, 1))[None, ...]
    feed = {"input": inp}
    if codeformer_w is not None:
        feed["weight"] = np.array(codeformer_w, dtype=np.float64)
    t0 = time.perf_counter()
    out = sess.run(None, feed)[0][0]
    dt = time.perf_counter() - t0
    out_rgb = np.clip((np.transpose(out, (1, 2, 0)) * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR), round(dt, 3)

ai_log = []
ai_raw_outputs = {}  # roi -> model -> img

# General SR models on 4 genuine ROIs (input = multi-frame temporal median to suppress compression noise!)
sess_span = ort.InferenceSession(os.path.join(MODELS, "span_kendata_x4.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
sess_esrgan = ort.InferenceSession(os.path.join(MODELS, "real_esrgan_x2.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])

for roi_name in ["gate_alcove", "door_stoop_shoes", "tree_camera", "left_yard_chairs", "gate_yunet_fp"]:
    src = mf_results[roi_name]["median"]
    # Ensure H, W are reasonable for CPU Real-ESRGAN (crop is <= 380x360)
    raw_dir = os.path.join(OUT_AI, roi_name, "raw_unwatermarked")
    lab_dir = os.path.join(OUT_AI, roi_name)
    os.makedirs(raw_dir, exist_ok=True)
    ai_raw_outputs[roi_name] = {}
    
    # SPAN x4 (if <= 260 px max side, run full; else resize down 0.5x first for speed? span is super fast!)
    out_span, dt_s = run_sr_onnx(sess_span, src)
    cv2.imwrite(os.path.join(raw_dir, "span_kendata_x4.png"), out_span)
    cv2.imwrite(os.path.join(lab_dir, "span_kendata_x4_STAMPED.png"), stamp_ai(out_span, f"AI-ESTIMATED (SPAN-x4) | NOT VERIFIED ORIGINAL"))
    ai_raw_outputs[roi_name]["span_x4"] = out_span
    ai_log.append({"roi": roi_name, "model": "span_kendata_x4.onnx", "input": f"mf_median(f1900-f1914)", "params": "scale=4", "infer_s": dt_s, "out_shape": list(out_span.shape), "risk": "Edge hallucination / texture synthesis at 4x"})
    
    # Real-ESRGAN x2 (requires even H, W for internal 2x pixel-unshuffle)
    # Cap input at 240px max dim for fast CPU runtime on gate_alcove
    if max(src.shape[:2]) > 240:
        scale_f = 240.0 / max(src.shape[:2])
        nh = max(2, (int(src.shape[0]*scale_f) // 2) * 2)
        nw = max(2, (int(src.shape[1]*scale_f) // 2) * 2)
        esr_in = cv2.resize(src, (nw, nh), interpolation=cv2.INTER_AREA)
    else:
        nh = max(2, (src.shape[0] // 2) * 2)
        nw = max(2, (src.shape[1] // 2) * 2)
        esr_in = src[:nh, :nw]
    out_esr, dt_e = run_sr_onnx(sess_esrgan, esr_in)
    cv2.imwrite(os.path.join(raw_dir, "real_esrgan_x2.png"), out_esr)
    cv2.imwrite(os.path.join(lab_dir, "real_esrgan_x2_STAMPED.png"), stamp_ai(out_esr, f"AI-ESTIMATED (Real-ESRGAN x2) | NOT VERIFIED ORIGINAL"))
    ai_raw_outputs[roi_name]["real_esrgan_x2"] = out_esr
    ai_log.append({"roi": roi_name, "model": "real_esrgan_x2.onnx", "input": f"mf_median(f1900-f1914) {esr_in.shape[1]}x{esr_in.shape[0]}", "params": "scale=2", "infer_s": dt_e, "out_shape": list(out_esr.shape), "risk": "GAN sharpening/texture invention"})

# Controlled Face Restoration Hallucination Test on YuNet false-positive gate pattern (gate_yunet_fp)
# Demonstrates scientifically what happens when blind face models run on ambiguous low-res CCTV patterns!
sess_gfp = ort.InferenceSession(os.path.join(MODELS, "gfpgan_1.4.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
sess_cf = ort.InferenceSession(os.path.join(MODELS, "codeformer.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
sess_rf = ort.InferenceSession(os.path.join(MODELS, "restoreformer_plus_plus.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])

test_roi = "gate_yunet_fp"
src_fp = mf_results[test_roi]["median"]
raw_fp = os.path.join(OUT_AI, test_roi, "raw_unwatermarked")
lab_fp = os.path.join(OUT_AI, test_roi)

for mname, fn_run in [
    ("gfpgan_1.4", lambda: run_face_onnx(sess_gfp, src_fp)),
    ("codeformer_w0.5", lambda: run_face_onnx(sess_cf, src_fp, codeformer_w=0.5)),
    ("codeformer_w0.9", lambda: run_face_onnx(sess_cf, src_fp, codeformer_w=0.9)),
    ("restoreformer_pp", lambda: run_face_onnx(sess_rf, src_fp)),
]:
    out_im, dt_m = fn_run()
    cv2.imwrite(os.path.join(raw_fp, f"{mname}.png"), out_im)
    cv2.imwrite(os.path.join(lab_fp, f"{mname}_STAMPED.png"), stamp_ai(out_im, f"AI-ESTIMATED ({mname}) | NOT VERIFIED ORIGINAL DETAIL"))
    ai_raw_outputs[test_roi][mname] = out_im
    ai_log.append({"roi": test_roi, "model": mname, "input": "mf_median(f1900-f1914) gate_yunet_fp (non-face FP test)", "params": "512x512 RGB [-1,1]", "infer_s": dt_m, "out_shape": list(out_im.shape), "risk": "SEVERE: Generative face prior hallucinates human facial features on metal gate bars!"})
    print(f"  AI face-prior test {mname}: {dt_m}s")

with open(os.path.join(OUT_AI, "ai_provenance_log.json"), "w") as f:
    json.dump(ai_log, f, indent=2)

# ---------------------------------------------------------
# 5. Scientific Validation Metrics & Inter-Model Divergence
# ---------------------------------------------------------
print("=== Computing validation metrics ===")
def edge_corr(a_bgr, b_bgr):
    ga = cv2.cvtColor(a_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gb = cv2.cvtColor(b_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ma = np.hypot(cv2.Sobel(ga, cv2.CV_32F, 1, 0), cv2.Sobel(ga, cv2.CV_32F, 0, 1)).ravel()
    mb = np.hypot(cv2.Sobel(gb, cv2.CV_32F, 1, 0), cv2.Sobel(gb, cv2.CV_32F, 0, 1)).ravel()
    if ma.std() < 1e-6 or mb.std() < 1e-6: return 0.0
    return float(np.corrcoef(ma, mb)[0, 1])

def eval_pair(orig_bgr, proc_bgr, roi_name, method_name):
    # Downsample processed output back to original ROI dimensions for pixel/structural fidelity check
    h, w = orig_bgr.shape[:2]
    proc_back = cv2.resize(proc_bgr, (w, h), interpolation=cv2.INTER_AREA) if proc_bgr.shape[:2] != (h, w) else proc_bgr
    s_val = float(ssim(orig_bgr, proc_back, channel_axis=2))
    p_val = float(psnr(orig_bgr, proc_back))
    ec_val = edge_corr(orig_bgr, proc_back)
    lap_orig = float(cv2.Laplacian(cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
    lap_proc = float(cv2.Laplacian(cv2.cvtColor(proc_back, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
    rmse = float(np.sqrt(np.mean((orig_bgr.astype(np.float32) - proc_back.astype(np.float32))**2)))
    return {
        "roi": roi_name,
        "method": method_name,
        "ssim_vs_orig": round(s_val, 4),
        "psnr_vs_orig_db": round(p_val, 2),
        "rmse_vs_orig": round(rmse, 2),
        "edge_corr_vs_orig": round(ec_val, 4),
        "lap_orig": round(lap_orig, 2),
        "lap_proc_downsampled": round(lap_proc, 2),
        "sharpness_ratio": round(lap_proc / max(lap_orig, 1e-6), 3),
    }

val_rows = []
for roi_name in ["gate_alcove", "door_stoop_shoes", "tree_camera", "left_yard_chairs", "gate_yunet_fp"]:
    orig = cons_results[roi_name]["original"]
    val_rows.append(eval_pair(orig, cons_results[roi_name]["dehazed"], roi_name, "cons_01_dehazed_dcp"))
    val_rows.append(eval_pair(orig, cons_results[roi_name]["denoised"], roi_name, "cons_03_denoised_nlm"))
    val_rows.append(eval_pair(orig, cons_results[roi_name]["final_1x"], roi_name, "cons_06_conservative_final"))
    val_rows.append(eval_pair(orig, mf_results[roi_name]["median"], roi_name, "mf_01_temporal_median_15f"))
    val_rows.append(eval_pair(orig, mf_results[roi_name]["tmean"], roi_name, "mf_02_trimmed_mean_15f"))
    val_rows.append(eval_pair(orig, mf_results[roi_name]["sr2x_rl"], roi_name, "mf_04_shift_and_add_2x_rl"))
    val_rows.append(eval_pair(orig, ai_raw_outputs[roi_name]["span_x4"], roi_name, "ai_span_kendata_x4"))
    val_rows.append(eval_pair(orig, ai_raw_outputs[roi_name]["real_esrgan_x2"], roi_name, "ai_real_esrgan_x2"))
    if roi_name == "gate_yunet_fp":
        for mk in ["gfpgan_1.4", "codeformer_w0.5", "codeformer_w0.9", "restoreformer_pp"]:
            val_rows.append(eval_pair(orig, ai_raw_outputs[roi_name][mk], roi_name, f"ai_face_{mk}"))

val_df = pd.DataFrame(val_rows)
val_df.to_csv(os.path.join(OUT_COMP, "validation_metrics.csv"), index=False)

# Inter-model divergence matrix on gate_yunet_fp (proves generative models disagree!)
fp_models = ["gfpgan_1.4", "codeformer_w0.5", "codeformer_w0.9", "restoreformer_pp"]
div_matrix = {}
for i, m1 in enumerate(fp_models):
    for j, m2 in enumerate(fp_models):
        if j <= i: continue
        a = ai_raw_outputs["gate_yunet_fp"][m1]
        b = ai_raw_outputs["gate_yunet_fp"][m2]
        div_matrix[f"{m1}_vs_{m2}"] = {
            "ssim": round(float(ssim(a, b, channel_axis=2)), 4),
            "psnr_db": round(float(psnr(a, b)), 2),
            "rmse": round(float(np.sqrt(np.mean((a.astype(np.float32)-b.astype(np.float32))**2))), 2),
            "edge_corr": round(edge_corr(a, b), 4),
        }
with open(os.path.join(OUT_COMP, "inter_model_divergence.json"), "w") as f:
    json.dump(div_matrix, f, indent=2)

# ---------------------------------------------------------
# 6. Build Visual Comparison Contact Sheets
# ---------------------------------------------------------
print("=== Building visual comparison sheets ===")
def make_panel(img_bgr, label, size=(320, 320), banner_color=(30, 30, 30)):
    rgb = cv2.cvtColor(cv2.resize(img_bgr, size, interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)
    canvas = Image.new("RGB", (size[0], size[1] + 28), banner_color)
    canvas.paste(Image.fromarray(rgb), (0, 28))
    dr = ImageDraw.Draw(canvas)
    dr.text((8, 7), label, fill=(245, 245, 245))
    return canvas

# Sheet 1: Full-frame Dehaze comparison (Best f1900 vs Hazy f4500 original & dehazed)
ff_sheet = Image.new("RGB", (2*640, 2*388), (15, 15, 15))
ff_sheet.paste(make_panel(ref_full, "A. Original Clear Frame (f01900, 01:51:16Z)", (640, 360), (20,60,20)), (0, 0))
ff_sheet.paste(make_panel(clear_full_cons, "B. Conservative DCP Dehaze (f01900)", (640, 360), (20,60,90)), (640, 0))
ff_sheet.paste(make_panel(hazy_full, "C. Original Heavy Haze/Fog Frame (f04500, 01:53:00Z)", (640, 360), (80,50,15)), (0, 388))
ff_sheet.paste(make_panel(hazy_full_cons, "D. Conservative DCP Dehaze (f04500)", (640, 360), (20,60,90)), (640, 388))
ff_sheet.save(os.path.join(OUT_COMP, "full_frame_dehaze_comparison.png"))

# Sheet 2: Master ROI Comparison Sheet (4 real ROIs x 5 columns: Original, Conservative, MF Median, Real-ESRGAN x2 [AI], SPAN x4 [AI])
roi_list = ["gate_alcove", "door_stoop_shoes", "tree_camera", "left_yard_chairs"]
cw, ch = 280, 280
master = Image.new("RGB", (5*cw, len(roi_list)*(ch+28) + 40), (12, 12, 12))
mdr = ImageDraw.Draw(master)
mdr.text((12, 12), "CAM1 FORENSIC ROI COMPARISON — Source (A) | Signal-Processed (B) | AI-ESTIMATED / NOT VERIFIED ORIGINAL (C)", fill=(255, 230, 180))
for r_idx, rn in enumerate(roi_list):
    y0 = 40 + r_idx * (ch + 28)
    panels = [
        (cons_results[rn]["original"], f"{rn}: Original [A]", (25, 70, 25)),
        (cons_results[rn]["final_2x"], "Conservative+RL [B]", (25, 60, 100)),
        (mf_results[rn]["sr2x_rl"], "Multi-Frame 15f SR2x [B]", (25, 85, 85)),
        (ai_raw_outputs[rn]["real_esrgan_x2"], "AI: Real-ESRGAN x2 [C]", (130, 25, 25)),
        (ai_raw_outputs[rn]["span_x4"], "AI: SPAN x4 [C]", (130, 25, 25)),
    ]
    for c_idx, (im, lbl, bc) in enumerate(panels):
        master.paste(make_panel(im, lbl, (cw, ch), bc), (c_idx*cw, y0))
master.save(os.path.join(OUT_FINAL, "FINAL_VISUAL_COMPARISON_CONTACT_SHEET.png"))
master.save(os.path.join(OUT_COMP, "roi_master_comparison.png"))

# Sheet 3: Generative Face-Prior Hallucination Demonstration (gate_yunet_fp — non-face metal gate!)
h_sheet = Image.new("RGB", (3*320, 2*348 + 40), (12, 12, 12))
hdr = ImageDraw.Draw(h_sheet)
hdr.text((12, 12), "HALLUCINATION AUDIT: YuNet False-Positive Metal Gate Crop (NOT A FACE) vs Blind Face-Restoration Models", fill=(255, 190, 190))
h_panels = [
    (mf_results["gate_yunet_fp"]["median"], "Source: Gate Pattern (NOT FACE) [A]", (25, 70, 25)),
    (cons_results["gate_yunet_fp"]["final_2x"], "Conservative+RL 2x [B]", (25, 60, 100)),
    (ai_raw_outputs["gate_yunet_fp"]["real_esrgan_x2"], "AI: Real-ESRGAN x2 [C]", (130, 25, 25)),
    (ai_raw_outputs["gate_yunet_fp"]["gfpgan_1.4"], "AI: GFPGAN v1.4 [C - EST]", (150, 15, 15)),
    (ai_raw_outputs["gate_yunet_fp"]["codeformer_w0.5"], "AI: CodeFormer w=0.5 [C - EST]", (150, 15, 15)),
    (ai_raw_outputs["gate_yunet_fp"]["restoreformer_pp"], "AI: RestoreFormer++ [C - EST]", (150, 15, 15)),
]
for i, (im, lbl, bc) in enumerate(h_panels):
    rr, cc = divmod(i, 3)
    h_sheet.paste(make_panel(im, lbl, (320, 320), bc), (cc*320, 40 + rr*348))
h_sheet.save(os.path.join(OUT_COMP, "ai_face_hallucination_audit.png"))
h_sheet.save(os.path.join(OUT_FINAL, "AI_FACE_HALLUCINATION_AUDIT.png"))

print("\n=== VALIDATION METRICS SUMMARY (sample) ===")
print(val_df.to_string(index=False))
print("\n=== INTER-MODEL DIVERGENCE (gate_yunet_fp) ===")
print(json.dumps(div_matrix, indent=2))
print("ALL PIPELINE STAGES COMPLETE!")
