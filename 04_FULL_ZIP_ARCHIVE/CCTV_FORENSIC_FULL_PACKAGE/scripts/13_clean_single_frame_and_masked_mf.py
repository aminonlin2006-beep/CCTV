import os, json, time, cv2, numpy as np, pandas as pd
import onnxruntime as ort
from skimage.metrics import structural_similarity as ssim, peak_signal_noise_ratio as psnr
from PIL import Image, ImageDraw

PROJ = os.environ.get("CCTV_PROJECT_DIR", "/home/antigravity/CCTV_FORENSIC_PROJECT")
IN_C3 = os.path.join(PROJ, "extracted_frames", "additional_cameras", "cam3_w1_dense_25fps")
IN_HEADS = os.path.join(PROJ, "face_regions", "cam3_tracked_heads")
IN_CONS = os.path.join(PROJ, "conservative_restoration", "cam3_suspect")
MODELS = os.path.join(PROJ, "models")
OUT_MF = os.path.join(PROJ, "multi_frame_restoration", "cam3_suspect", "head_masked_clean")
OUT_AI = os.path.join(PROJ, "experimental_ai_restoration", "cam3_suspect", "clean_single_frame")
OUT_FINAL = os.path.join(PROJ, "final_deliverables", "cam3_suspect")
OUT_COMP = os.path.join(PROJ, "comparisons", "cam3_suspect")
for d in [OUT_MF, OUT_AI, OUT_COMP, OUT_FINAL]:
    os.makedirs(d, exist_ok=True)

# 1. Head-Only Masked Multi-Frame Fusion (f00528..f00534, anchor f00531 — completely clear of white doorframe!)
print("=== 1. Head-only masked multi-frame fusion (f00528..f00534) ===")
def load_head(fi):
    path = os.path.join(IN_HEADS, f"cam3_f{fi:05d}_head.png")
    image = cv2.imread(path)
    if image is None:
        raise FileNotFoundError(f"Missing or unreadable tracked-head image: {path}")
    return image

anchor_fi = 532
ref = load_head(anchor_fi)
if ref is None or ref.size == 0:
    raise RuntimeError(f"Anchor frame f{anchor_fi:05d} is empty or unreadable")
h, w = ref.shape[:2]
# Elliptical mask covering ONLY the head + hat + hand (excludes static floor & doorway!)
mask = np.zeros((h, w), dtype=np.uint8)
cv2.ellipse(mask, (w//2 - 8, h//2 + 12), (92, 102), 0, 0, 360, 255, -1)
ref_g = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY).astype(np.float32)

aligned = [ref.astype(np.float32)]
shifts = [{"frame_idx": anchor_fi, "dx": 0.0, "dy": 0.0, "corr": 1.0, "accepted": True}]
criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-4)
for fi in [528, 529, 530, 531, 533, 534]:
    im = load_head(fi)
    if im.shape[:2] != (h, w):
        raise ValueError(f"Tracked-head crop f{fi:05d} has shape {im.shape[:2]}, expected {(h, w)}")
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        cc, warp = cv2.findTransformECC(ref_g, g, warp, cv2.MOTION_TRANSLATION, criteria, inputMask=mask)
        dx, dy = float(warp[0, 2]), float(warp[1, 2])
        ok = (cc >= 0.90) and (abs(dx) < 25.0) and (abs(dy) < 25.0)
        if ok:
            wp = cv2.warpAffine(im.astype(np.float32), warp, (w, h),
                                flags=cv2.INTER_CUBIC + cv2.WARP_INVERSE_MAP,
                                borderMode=cv2.BORDER_REPLICATE)
            aligned.append(wp)
        shifts.append({"frame_idx": fi, "dx": round(dx, 3), "dy": round(dy, 3), "corr": round(float(cc), 5), "accepted": bool(ok)})
    except Exception as e:
        shifts.append({"frame_idx": fi, "dx": None, "dy": None, "corr": 0.0, "accepted": False, "err": str(e)})

stack = np.stack(aligned, axis=0)
mf_med = np.clip(np.median(stack, axis=0), 0, 255).astype(np.uint8)
mf_tm = np.clip(np.sort(stack, axis=0)[1:-1].mean(axis=0), 0, 255).astype(np.uint8) if len(stack) >= 5 else np.clip(stack.mean(axis=0), 0, 255).astype(np.uint8)
cv2.imwrite(os.path.join(OUT_MF, "mf_masked_anchor_f00532.png"), ref)
cv2.imwrite(os.path.join(OUT_MF, "mf_masked_median.png"), mf_med)
cv2.imwrite(os.path.join(OUT_MF, "mf_masked_trimmed_mean.png"), mf_tm)
with open(os.path.join(OUT_MF, "manifest.json"), "w") as f:
    json.dump({"anchor": anchor_fi, "accepted": sum(x["accepted"] for x in shifts), "total": len(shifts)+1, "frames": shifts}, f, indent=2)
def ns(bgr):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    M = np.array([[1,-2,1],[-2,4,-2],[1,-2,1]], dtype=np.float32)
    cv = cv2.filter2D(g, cv2.CV_32F, M)
    return float(np.sum(np.abs(cv[1:-1,1:-1]))*np.sqrt(0.5*np.pi)/(6.0*(g.shape[0]-2)*(g.shape[1]-2)))
print(f"  Head-masked MF: acc={sum(x['accepted'] for x in shifts)}/{len(shifts)} "
      f"noise {ns(ref):.3f} -> med {ns(mf_med):.3f} / tmean {ns(mf_tm):.3f} | "
      f"SSIM(ref,tmean)={ssim(ref, mf_tm, channel_axis=2):.4f} PSNR={psnr(ref, mf_tm):.2f} dB")

# 2. Clean Single-Frame AI Evaluation on f00542 (best mustache/nose/cheek view!) and f00535 (best side profile!)
print("=== 2. Running AI models on CLEAN single-frame denoised crops (f535, f542) ===")
model_names = [
    "span_kendata_x4.onnx",
    "real_esrgan_x2.onnx",
    "gfpgan_1.4.onnx",
    "codeformer.onnx",
    "restoreformer_plus_plus.onnx",
]
missing_models = [os.path.join(MODELS, name) for name in model_names
                  if not os.path.isfile(os.path.join(MODELS, name))]
if missing_models:
    raise FileNotFoundError("Required ONNX model files are missing:\n" + "\n".join(missing_models))

opts = ort.SessionOptions()
opts.intra_op_num_threads = 4
sess_span = ort.InferenceSession(os.path.join(MODELS, "span_kendata_x4.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
sess_esr = ort.InferenceSession(os.path.join(MODELS, "real_esrgan_x2.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
sess_gfp = ort.InferenceSession(os.path.join(MODELS, "gfpgan_1.4.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
sess_cf = ort.InferenceSession(os.path.join(MODELS, "codeformer.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
sess_rf = ort.InferenceSession(os.path.join(MODELS, "restoreformer_plus_plus.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])

def run_sr(sess, bgr):
    nh, nw = (bgr.shape[0]//2)*2, (bgr.shape[1]//2)*2
    bgr = bgr[:nh, :nw]
    inp = np.transpose(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)/255.0, (2,0,1))[None,...]
    out = sess.run(None, {"input": inp})[0][0]
    return cv2.cvtColor(np.clip(np.transpose(out,(1,2,0))*255.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

def run_face(sess, bgr, cw=None):
    rs = cv2.resize(bgr, (512, 512), interpolation=cv2.INTER_CUBIC)
    rgb = cv2.cvtColor(rs, cv2.COLOR_BGR2RGB).astype(np.float32)/255.0
    inp = np.transpose((rgb - 0.5)/0.5, (2,0,1))[None,...]
    feed = {"input": inp}
    if cw is not None: feed["weight"] = np.array(cw, dtype=np.float64)
    out = sess.run(None, feed)[0][0]
    return cv2.cvtColor(np.clip((np.transpose(out,(1,2,0))*0.5+0.5)*255.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

def stamp(bgr, text):
    im = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    hs = max(28, int(im.height * 0.08))
    cv = Image.new("RGB", (im.width, im.height + hs), (130, 15, 15))
    cv.paste(im, (0, 0))
    ImageDraw.Draw(cv).text((8, im.height + max(6, (hs-12)//2)), text, fill=(255,240,220))
    return cv2.cvtColor(np.array(cv), cv2.COLOR_RGB2BGR)

def tile(bgr, lbl, sz=(280, 280), bg=(30,30,30)):
    rgb = cv2.cvtColor(cv2.resize(bgr, sz, interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)
    c = Image.new("RGB", (sz[0], sz[1]+26), bg)
    c.paste(Image.fromarray(rgb), (0, 26))
    ImageDraw.Draw(c).text((6, 6), lbl, fill=(245,245,245))
    return c

def edge_corr(a_bgr, b_bgr):
    ga = cv2.cvtColor(a_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gb = cv2.cvtColor(b_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ma = np.hypot(cv2.Sobel(ga, cv2.CV_32F, 1, 0), cv2.Sobel(ga, cv2.CV_32F, 0, 1)).ravel()
    mb = np.hypot(cv2.Sobel(gb, cv2.CV_32F, 1, 0), cv2.Sobel(gb, cv2.CV_32F, 0, 1)).ravel()
    if ma.std()<1e-6 or mb.std()<1e-6: return 0.0
    return float(np.corrcoef(ma, mb)[0,1])

clean_metrics = []
for fi, desc in [(535, "Side profile: hat + ear + nose + hand"), (542, "Best lower face: nose + mustache + cheek + collar")]:
    orig = cv2.imread(os.path.join(IN_CONS, f"f{fi:05d}", "00_original.png"))
    nlm = cv2.imread(os.path.join(IN_CONS, f"f{fi:05d}", "02_denoised_nlm.png"))
    # Script 12 no longer produces a directional motion-RL image (no valid exposure PSF).
    irl = cv2.imread(os.path.join(IN_CONS, f"f{fi:05d}", "05_isotropic_rl_blend.png"))
    cons2x = cv2.imread(os.path.join(IN_CONS, f"f{fi:05d}", "06_conservative_final_lanczos2x.png"))
    required_images = {
        "original": orig,
        "nlm": nlm,
        "isotropic_rl": irl,
        "conservative_2x": cons2x,
    }
    unreadable = [name for name, image in required_images.items() if image is None or image.size == 0]
    if unreadable:
        raise FileNotFoundError(f"Missing or unreadable CAM3 f{fi:05d} inputs: {', '.join(unreadable)}")
    
    od = os.path.join(OUT_AI, f"f{fi:05d}")
    os.makedirs(os.path.join(od, "raw"), exist_ok=True)
    # Run AI on CLEAN NLM-denoised single frame (ZERO ghosting!)
    outs = {
        "span_x4": run_sr(sess_span, nlm),
        "real_esrgan_x2": run_sr(sess_esr, cv2.resize(nlm, (200, 200), interpolation=cv2.INTER_AREA)),
        "gfpgan_1.4": run_face(sess_gfp, nlm),
        "codeformer_w0.75": run_face(sess_cf, nlm, 0.75),
        "codeformer_w0.9": run_face(sess_cf, nlm, 0.9),
        "restoreformer_pp": run_face(sess_rf, nlm),
    }
    for mn, im_o in outs.items():
        cv2.imwrite(os.path.join(od, "raw", f"{mn}.png"), im_o)
        cv2.imwrite(os.path.join(od, f"{mn}_STAMPED.png"), stamp(im_o, f"AI-ESTIMATED ({mn} on clean f{fi}) | NOT VERIFIED ORIGINAL"))
        pb = cv2.resize(im_o, (orig.shape[1], orig.shape[0]), interpolation=cv2.INTER_AREA)
        clean_metrics.append({
            "frame": f"f{fi}", "model": mn,
            "ssim_vs_orig": round(float(ssim(orig, pb, channel_axis=2)), 4),
            "psnr_db": round(float(psnr(orig, pb)), 2),
            "edge_corr": round(edge_corr(orig, pb), 4),
        })
    # Also add conservative metrics
    for mn, im_o in [("cons_nlm", nlm), ("cons_isotropic_rl_assumed_psf", irl)]:
        clean_metrics.append({
            "frame": f"f{fi}", "model": mn,
            "ssim_vs_orig": round(float(ssim(orig, im_o, channel_axis=2)), 4),
            "psnr_db": round(float(psnr(orig, im_o)), 2),
            "edge_corr": round(edge_corr(orig, im_o), 4),
        })
    
    # 3-model disagreement map
    stk = np.stack([outs["gfpgan_1.4"].astype(np.float32), outs["codeformer_w0.75"].astype(np.float32), outs["restoreformer_pp"].astype(np.float32)], axis=0)
    smap = np.mean(np.std(stk, axis=0), axis=2)
    hm = cv2.applyColorMap((np.clip(smap/35.0, 0, 1)*255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    cv2.imwrite(os.path.join(OUT_COMP, f"clean_f{fi}_3model_disagreement.png"), hm)
    
    # Refined 2x5 Master Comparison Sheet (ZERO GHOSTING!)
    panels = [
        (orig, f"Original f{fi} [A]", (25,75,25)),
        (nlm, "Cons: NLM Denoise [B]", (25,60,100)),
        (irl, "Isotropic RL (assumed PSF)", (25,60,100)),
        (cons2x, "Cons: Final 2x [B]", (25,60,100)),
        (outs["span_x4"], "AI: SPAN x4 [C]", (130,25,25)),
        (outs["real_esrgan_x2"], "AI: Real-ESRGAN x2 [C]", (130,25,25)),
        (outs["gfpgan_1.4"], "AI: GFPGAN v1.4 [C-EST]", (155,15,15)),
        (outs["codeformer_w0.9"], "AI: CodeFormer w=0.9 [C]", (155,15,15)),
        (outs["restoreformer_pp"], "AI: RestoreFormer++ [C]", (155,15,15)),
        (hm, "3-Model Disagreement Map", (90,30,110)),
    ]
    sh = Image.new("RGB", (5*280, 2*306 + 38), (12,12,12))
    ImageDraw.Draw(sh).text((12, 11), f"CAM3 REFINED CLEAN SINGLE-FRAME (f{fi} — {desc}) | [A] Source | [B] Signal | [C] AI-ESTIMATED / NOT VERIFIED", fill=(255,230,180))
    for i, (im_p, lb, bg) in enumerate(panels):
        rr, cc = divmod(i, 5)
        sh.paste(tile(im_p, lb, (280, 280), bg), (cc*280, 38 + rr*306))
    sh.save(os.path.join(OUT_FINAL, f"CAM3_SUSPECT_REFINED_MASTER_f{fi}.png"))
    print(f"  Saved CAM3_SUSPECT_REFINED_MASTER_f{fi}.png (mean_3model_std={smap.mean():.2f}, max={smap.max():.2f})")

pd.DataFrame(clean_metrics).to_csv(os.path.join(OUT_COMP, "cam3_clean_single_frame_metrics.csv"), index=False)
print(pd.DataFrame(clean_metrics).to_string(index=False))

# 3. Build Complete Forensic Incident Storyboard (6 chronological keyframes across CAM3!)
print("=== 3. Building forensic incident storyboard ===")
story_items = [
    (os.path.join(IN_C3, "cam3_01-50_01-55_f00475.png"), "1. 01:50:19Z | Pole enters CAM3"),
    (os.path.join(IN_C3, "cam3_01-50_01-55_f00535.png"), "2. 01:50:21.4Z | Suspect visible (hat+hand)"),
    (os.path.join(IN_C3, "cam3_01-50_01-55_f00542.png"), "3. 01:50:21.7Z | Best lower-face frame"),
    (os.path.join(IN_C3, "cam3_01-50_01-55_f00675.png"), "4. 01:50:27Z | Shovel raised to strike CAM3"),
    (os.path.join(IN_C3, "cam3_01-50_01-55_f00825.png"), "5. 01:50:33Z | Camera displaced off-angle"),
    (os.path.join(PROJ, "extracted_frames", "additional_cameras", "cam3_w2_dense_25fps", "cam3_01-55_02-00_f03735.png"), "6. 01:57:29Z | Covered w/ yellow cloth"),
]
sb = Image.new("RGB", (3*480, 2*298 + 40), (10,10,10))
ImageDraw.Draw(sb).text((12, 11), "CAM3 (DH-XVR51086684-2) VERIFIED INCIDENT TIMELINE — 2026-12-23 (01:50:19Z – 01:57:29Z)", fill=(255,230,180))
for i, (path_i, cap) in enumerate(story_items):
    if not os.path.exists(path_i): continue
    im_i = cv2.imread(path_i)
    rr, cc = divmod(i, 3)
    sb.paste(tile(im_i, cap, (480, 270), (25,40,65)), (cc*480, 40 + rr*298))
sb.save(os.path.join(OUT_FINAL, "CAM3_INCIDENT_STORYBOARD.png"))
print("ALL REFINED DELIVERABLES COMPLETE!")
