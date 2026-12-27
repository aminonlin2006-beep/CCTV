import os, time, av, cv2, numpy as np
import pandas as pd
import onnxruntime as ort
from skimage.metrics import structural_similarity as ssim, peak_signal_noise_ratio as psnr
from PIL import Image, ImageDraw, ImageFont

PROJ = "/home/antigravity/CCTV_FORENSIC_PROJECT"
ORIG = os.path.join(PROJ, "originals")
MODS = os.path.join(PROJ, "models")
OUT_CONS = os.path.join(PROJ, "conservative_restoration", "cam1_and_cam7")
OUT_MF = os.path.join(PROJ, "multi_frame_restoration", "cam1_and_cam7")
OUT_AI = os.path.join(PROJ, "experimental_ai_restoration", "cam1_and_cam7")
OUT_DEL = os.path.join(PROJ, "final_deliverables", "cam1_cam7_reconstruction")
for d in (OUT_CONS, OUT_MF, OUT_AI, OUT_DEL):
    os.makedirs(d, exist_ok=True)

# Fonts
def get_font(sz=16):
    for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"]:
        if os.path.exists(p): return ImageFont.truetype(p, sz)
    return ImageFont.load_default()

# ONNX Sessions (CPU-only)
sess_span = ort.InferenceSession(os.path.join(MODS, "span_kendata_x4.onnx"), providers=["CPUExecutionProvider"])
sess_esr = ort.InferenceSession(os.path.join(MODS, "real_esrgan_x2.onnx"), providers=["CPUExecutionProvider"])

def run_onnx_sr(sess, bgr, force_even=False):
    img = bgr
    if force_even:
        h, w = img.shape[:2]
        img = img[:(h//2)*2, :(w//2)*2]
    inp = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    inp = np.transpose(inp, (2, 0, 1))[None, ...]
    name = sess.get_inputs()[0].name
    out = sess.run(None, {name: inp})[0][0]
    out = np.clip(np.transpose(out, (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)

def dcp_dehaze_gentle(bgr, omega=0.55, t0=0.35, win=15):
    """Conservative Dark Channel Prior fog suppression with bounded transmission t0 to avoid artifacts."""
    img = bgr.astype(np.float32) / 255.0
    min_ch = np.min(img, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (win, win))
    dark = cv2.erode(min_ch, kernel)
    # Atmospheric light = median of brightest 0.2% dark-channel pixels
    n_pix = max(1, int(dark.size * 0.002))
    idx = np.argpartition(dark.ravel(), -n_pix)[-n_pix:]
    A = np.median(img.reshape(-1, 3)[idx], axis=0)
    A = np.clip(A, 0.35, 1.0)
    norm_min = np.min(img / A[None, None, :], axis=2)
    dark_n = cv2.erode(norm_min, kernel)
    trans = 1.0 - omega * dark_n
    # Smooth transmission with Gaussian (guided-lite) to suppress halos
    trans = cv2.GaussianBlur(trans, (0, 0), 7.0)
    trans = np.clip(trans, t0, 1.0)
    out = (img - A[None, None, :]) / trans[:, :, None] + A[None, None, :]
    return np.clip(out * 255.0, 0, 255).astype(np.uint8)

def conservative_pipeline(bgr, is_ir=False, dehaze_omega=0.50):
    # Stage 1: Gentle dehazing
    s1 = dcp_dehaze_gentle(bgr, omega=dehaze_omega, t0=0.38, win=13)
    # Stage 2: Bilateral deblock (HEVC blocking reduction while keeping edges)
    s2 = cv2.bilateralFilter(s1, d=5, sigmaColor=18, sigmaSpace=18)
    # Stage 3: NLM denoise
    if is_ir:
        g = cv2.cvtColor(s2, cv2.COLOR_BGR2GRAY)
        gn = cv2.fastNlMeansDenoising(g, None, h=4.0, templateWindowSize=7, searchWindowSize=21)
        s3 = cv2.cvtColor(gn, cv2.COLOR_GRAY2BGR)
    else:
        s3 = cv2.fastNlMeansDenoisingColored(s2, None, h=4.0, hColor=4.0, templateWindowSize=7, searchWindowSize=21)
    # Stage 4: LAB CLAHE + mild percentile stretch
    lab = cv2.cvtColor(s3, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    p1, p99 = np.percentile(l, (1.0, 99.0))
    l_st = np.clip((l.astype(np.float32) - p1) * 255.0 / max(p99 - p1, 1.0), 0, 255).astype(np.uint8)
    l_cl = cv2.createCLAHE(clipLimit=1.8 if is_ir else 1.6, tileGridSize=(6, 6)).apply(l_st)
    s4 = cv2.cvtColor(cv2.merge([l_cl, a, b]), cv2.COLOR_LAB2BGR)
    # Stage 5: Mild unsharp mask + Lanczos 2x
    blur = cv2.GaussianBlur(s4, (0, 0), 1.0)
    s5 = cv2.addWeighted(s4, 1.45, blur, -0.45, 0)
    s5_2x = cv2.resize(s5, (s5.shape[1]*2, s5.shape[0]*2), interpolation=cv2.INTER_LANCZOS4)
    return s1, s2, s3, s4, s5, s5_2x

def noise_sigma(bgr):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # Immerkaer robust Laplacian noise estimator
    k = np.array([[1,-2,1],[-2,4,-2],[1,-2,1]], dtype=np.float32)
    resp = cv2.filter2D(g, -1, k)
    return float(np.sum(np.abs(resp)) * np.sqrt(0.5 * np.pi) / (6.0 * max(1, (g.shape[0]-2)*(g.shape[1]-2))))

def metrics(raw, proc):
    h, w = raw.shape[:2]
    pr = cv2.resize(proc, (w, h), interpolation=cv2.INTER_AREA) if proc.shape[:2] != (h, w) else proc
    rg = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    pg = cv2.cvtColor(pr, cv2.COLOR_BGR2GRAY)
    p_val = float(psnr(rg, pg, data_range=255))
    s_val = float(ssim(rg, pg, data_range=255))
    e1 = cv2.Sobel(rg, cv2.CV_32F, 1, 0)**2 + cv2.Sobel(rg, cv2.CV_32F, 0, 1)**2
    e2 = cv2.Sobel(pg, cv2.CV_32F, 1, 0)**2 + cv2.Sobel(pg, cv2.CV_32F, 0, 1)**2
    ec = float(np.corrcoef(e1.ravel(), e2.ravel())[0, 1]) if e1.std() > 0 and e2.std() > 0 else 0.0
    lap_r = float(cv2.Laplacian(rg, cv2.CV_64F).var())
    lap_p = float(cv2.Laplacian(pg, cv2.CV_64F).var())
    return p_val, s_val, ec, noise_sigma(raw), noise_sigma(pr), lap_r, lap_p

def stamp_ai_banner(bgr, label="AI-ESTIMATED / NOT VERIFIED ORIGINAL DETAIL"):
    out = bgr.copy()
    bar_h = max(24, int(out.shape[0] * 0.08))
    canvas = np.zeros((out.shape[0] + bar_h, out.shape[1], 3), dtype=np.uint8)
    canvas[:bar_h, :] = (25, 20, 185)  # Forensic Red BGR
    canvas[bar_h:, :] = out
    pil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(pil)
    f = get_font(max(11, min(18, bar_h - 8)))
    dr.text((8, max(2, (bar_h - 16)//2)), label, fill=(255, 255, 255), font=f)
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

def masked_mf_fusion(frames_bgr, anchor_idx, mask_xywh=None, min_cc=0.72):
    """Conservative elliptical target-masked ECC alignment + trimmed-mean fusion."""
    anchor = frames_bgr[anchor_idx]
    h, w = anchor.shape[:2]
    ag = cv2.cvtColor(anchor, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mask = np.zeros((h, w), dtype=np.uint8)
    if mask_xywh:
        cx, cy, rx, ry = mask_xywh
        cv2.ellipse(mask, (cx, cy), (rx, ry), 0, 0, 360, 255, -1)
    else:
        cv2.ellipse(mask, (w//2, h//2), (int(w*0.38), int(h*0.42)), 0, 0, 360, 255, -1)
    accepted = [anchor.astype(np.float32)]
    ccs = [1.0]
    for i, fr in enumerate(frames_bgr):
        if i == anchor_idx: continue
        fg = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        warp = np.eye(2, 3, dtype=np.float32)
        try:
            cc, warp = cv2.findTransformECC(ag, fg, warp, cv2.MOTION_TRANSLATION,
                                            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-4),
                                            mask, 3)
            if cc >= min_cc and abs(warp[0, 2]) < 25 and abs(warp[1, 2]) < 25:
                wf = cv2.warpAffine(fr, warp, (w, h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                                    borderMode=cv2.BORDER_REPLICATE)
                accepted.append(wf.astype(np.float32))
                ccs.append(float(cc))
        except cv2.error:
            pass
    stack = np.stack(accepted, axis=0)
    if len(accepted) >= 4:
        # Trimmed mean (drop min & max per pixel)
        s_sorted = np.sort(stack, axis=0)
        fused = np.mean(s_sorted[1:-1], axis=0)
    else:
        fused = np.mean(stack, axis=0)
    return np.clip(fused, 0, 255).astype(np.uint8), len(accepted), len(frames_bgr), float(np.mean(ccs))

def extract_range(fn, f_start, f_end):
    c = av.open(os.path.join(ORIG, fn))
    s = c.streams.video[0]
    out = {}
    for fi, fr in enumerate(c.decode(s)):
        if fi > f_end: break
        if fi >= f_start:
            out[fi] = fr.to_ndarray(format="bgr24")
    c.close()
    return out

def build_board(title, panels, out_path, tile_w=380):
    """panels: list of (label, bgr, accent_rgb)"""
    # Resize all to same height based on aspect of first
    h0, w0 = panels[0][1].shape[:2]
    tile_h = int(tile_w * h0 / w0)
    cols = min(len(panels), 5)
    rows = (len(panels) + cols - 1) // cols
    hdr = 52
    sh = Image.new("RGB", (cols*(tile_w+12)+12, hdr + rows*(tile_h+38)+12), (16, 18, 22))
    dr = ImageDraw.Draw(sh)
    dr.text((16, 14), title, fill=(240, 245, 255), font=get_font(20))
    f_lbl = get_font(13)
    for i, (lbl, bgr, col) in enumerate(panels):
        r, c = divmod(i, cols)
        x0 = 12 + c*(tile_w+12)
        y0 = hdr + r*(tile_h+38)
        p = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        sh.paste(p, (x0, y0))
        dr.rectangle([x0, y0, x0+tile_w-1, y0+tile_h-1], outline=col, width=2)
        dr.text((x0+2, y0+tile_h+6), lbl, fill=col, font=f_lbl)
    sh.save(out_path)
    print(f"  Board saved: {os.path.basename(out_path)}", flush=True)

def process_target(tag, raw_crop, mf_stack_crops, anchor_idx, is_ir, dehaze_w, metrics_list, mask_xywh=None):
    print(f"\n--- Processing {tag} ({raw_crop.shape[1]}x{raw_crop.shape[0]}) ---", flush=True)
    cv2.imwrite(os.path.join(OUT_CONS, f"{tag}_raw.png"), raw_crop)
    s1, s2, s3, s4, s5, s5_2x = conservative_pipeline(raw_crop, is_ir=is_ir, dehaze_omega=dehaze_w)
    cv2.imwrite(os.path.join(OUT_CONS, f"{tag}_cons_dehaze_clahe.png"), s4)
    cv2.imwrite(os.path.join(OUT_CONS, f"{tag}_cons_final_2x.png"), s5_2x)

    # Multi-frame fusion on conservative dehazed/denoised stack (avoid fog drift before ECC)
    mf_n, mf_tot, mf_cc = 1, 1, 1.0
    mf_final = s4
    if mf_stack_crops and len(mf_stack_crops) >= 3:
        stack_deh = [dcp_dehaze_gentle(x, omega=dehaze_w*0.8, t0=0.40, win=13) for x in mf_stack_crops]
        mf_raw, mf_n, mf_tot, mf_cc = masked_mf_fusion(stack_deh, anchor_idx, mask_xywh=mask_xywh, min_cc=0.70)
        # Apply light NLM + CLAHE + 2x Lanczos on fused image
        if is_ir:
            g = cv2.cvtColor(mf_raw, cv2.COLOR_BGR2GRAY)
            gn = cv2.fastNlMeansDenoising(g, None, h=3.5, templateWindowSize=7, searchWindowSize=21)
            mf_n_img = cv2.cvtColor(gn, cv2.COLOR_GRAY2BGR)
        else:
            mf_n_img = cv2.fastNlMeansDenoisingColored(mf_raw, None, h=3.5, hColor=3.5, templateWindowSize=7, searchWindowSize=21)
        lab = cv2.cvtColor(mf_n_img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        p1, p99 = np.percentile(l, (1.0, 99.0))
        l = np.clip((l.astype(np.float32)-p1)*255.0/max(p99-p1,1.0),0,255).astype(np.uint8)
        l = cv2.createCLAHE(1.8, (6,6)).apply(l)
        mf_final = cv2.cvtColor(cv2.merge([l,a,b]), cv2.COLOR_LAB2BGR)
        cv2.imwrite(os.path.join(OUT_MF, f"{tag}_mf_fused_{mf_n}of{mf_tot}.png"), mf_final)

    # AI Super-Resolution [C — AI-ESTIMATED / NOT VERIFIED ORIGINAL DETAIL] on clean single-frame s4 (NOT ghosted MF)
    t0 = time.time()
    ai_span = run_onnx_sr(sess_span, s4, force_even=False)
    t_span = time.time() - t0
    t0 = time.time()
    ai_esr = run_onnx_sr(sess_esr, s4, force_even=True)
    t_esr = time.time() - t0

    cv2.imwrite(os.path.join(OUT_AI, f"{tag}_SPAN_x4_UNVERIFIED.png"), stamp_ai_banner(ai_span, f"AI-ESTIMATED / NOT VERIFIED — SPAN-Kendata x4 ({tag})"))
    cv2.imwrite(os.path.join(OUT_AI, f"{tag}_RealESRGAN_x2_UNVERIFIED.png"), stamp_ai_banner(ai_esr, f"AI-ESTIMATED / NOT VERIFIED — Real-ESRGAN x2 ({tag})"))

    # Metrics vs Raw
    for m_name, img, dt in [
        ("cons_dcp_clahe", s4, 0.0),
        ("cons_sharp_2x", s5_2x, 0.0),
        (f"mf_masked_{mf_n}of{mf_tot}", mf_final, 0.0),
        ("AI_SPAN_x4", ai_span, t_span),
        ("AI_RealESRGAN_x2", ai_esr, t_esr),
    ]:
        pv, sv, ec, nr, np_, lr, lp = metrics(raw_crop, img)
        metrics_list.append({
            "target": tag, "method": m_name, "psnr_db": round(pv, 2), "ssim": round(sv, 4),
            "edge_corr": round(ec, 4), "noise_raw": round(nr, 3), "noise_out": round(np_, 3),
            "lap_raw": round(lr, 1), "lap_out": round(lp, 1),
            "mf_accepted": mf_n if "mf" in m_name else 1, "mf_total": mf_tot if "mf" in m_name else 1,
            "mf_mean_cc": round(mf_cc, 4) if "mf" in m_name else 1.0,
            "time_s": round(dt, 2)
        })
        print(f"  {m_name:20s}: PSNR={pv:5.2f} SSIM={sv:.4f} edge={ec:.4f} σ={nr:.2f}->{np_:.2f}", flush=True)

    return raw_crop, s4, s5_2x, mf_final, ai_span, ai_esr, mf_n, mf_tot, mf_cc

def main():
    metrics_list = []

    # 1. CAM1 Person 2 @ 01:50:28 (exact simultaneous frame during CAM3 attack!)
    print("=== TARGET 1: CAM1 Person 2 @ 01:50:28 (simultaneous w/ CAM3 smash) ===")
    fr_c1_50 = extract_range("cam1_01-50_01-55.dav", 695, 712)
    box_c1_50 = (1390, 340, 1555, 555)
    crops_c1_50 = [fr_c1_50[k][box_c1_50[1]:box_c1_50[3], box_c1_50[0]:box_c1_50[2]] for k in sorted(fr_c1_50) if k in (698,699,700,701,702,703,704)]
    raw, s4, s5_2x, mf, sp, esr, mn, mt, mcc = process_target(
        "cam1_p2_01-50-28_f700", fr_c1_50[700][box_c1_50[1]:box_c1_50[3], box_c1_50[0]:box_c1_50[2]],
        crops_c1_50, anchor_idx=2, is_ir=False, dehaze_w=0.45, metrics_list=metrics_list,
        mask_xywh=(92, 95, 38, 72)
    )
    build_board("CAM1 — PERSON 2 @ 01:50:28 (f00700) [SIMULTANEOUS WITH CAM3 ATTACK]", [
        ("[A] Raw Original Crop", raw, (180,180,180)),
        ("[B] Conservative DCP+NLM+CLAHE", s4, (80,220,120)),
        (f"[B-MF] Masked Fusion ({mn}/{mt}, CC={mcc:.2f})", mf, (80,200,255)),
        ("[C-AI*] SPAN-Kendata x4 (UNVERIFIED)", stamp_ai_banner(sp, "AI-ESTIMATED / NOT VERIFIED"), (255,90,90)),
        ("[C-AI*] Real-ESRGAN x2 (UNVERIFIED)", stamp_ai_banner(esr, "AI-ESTIMATED / NOT VERIFIED"), (255,90,90)),
    ], os.path.join(OUT_DEL, "CAM1_PERSON2_01-50-28_RECONSTRUCTION.png"), tile_w=340)

    # 2. CAM1 Person 2 @ 01:47:20 & 01:47:22.8 (flashlight event!)
    print("=== TARGET 2: CAM1 Person 2 @ 01:47:22.8 (f03570 flashlight) ===")
    fr_c1_47 = extract_range("cam1_01-45_01-50.dav", 3566, 3574)
    box_c1_47 = (1390, 340, 1555, 555)
    crops_c1_47 = [fr_c1_47[k][box_c1_47[1]:box_c1_47[3], box_c1_47[0]:box_c1_47[2]] for k in sorted(fr_c1_47)]
    raw, s4, s5_2x, mf, sp, esr, mn, mt, mcc = process_target(
        "cam1_p2_01-47-22_f3570", fr_c1_47[3570][box_c1_47[1]:box_c1_47[3], box_c1_47[0]:box_c1_47[2]],
        crops_c1_47, anchor_idx=4, is_ir=False, dehaze_w=0.45, metrics_list=metrics_list,
        mask_xywh=(92, 95, 38, 72)
    )
    build_board("CAM1 — PERSON 2 @ 01:47:22.8 (f03570) [FLASHLIGHT AT ALCOVE CORNER]", [
        ("[A] Raw Original Crop", raw, (180,180,180)),
        ("[B] Conservative DCP+NLM+CLAHE", s4, (80,220,120)),
        (f"[B-MF] Masked Fusion ({mn}/{mt}, CC={mcc:.2f})", mf, (80,200,255)),
        ("[C-AI*] SPAN-Kendata x4 (UNVERIFIED)", stamp_ai_banner(sp, "AI-ESTIMATED / NOT VERIFIED"), (255,90,90)),
        ("[C-AI*] Real-ESRGAN x2 (UNVERIFIED)", stamp_ai_banner(esr, "AI-ESTIMATED / NOT VERIFIED"), (255,90,90)),
    ], os.path.join(OUT_DEL, "CAM1_PERSON2_01-47-22_RECONSTRUCTION.png"), tile_w=340)

    # 3. CAM7 BOTH PEOPLE TOGETHER @ 01:48:39 (f05475)
    print("=== TARGET 3: CAM7 BOTH PEOPLE @ 01:48:39 (f05475) ===")
    fr_c7_39 = extract_range("cam7_01-45_01-50.dav", 5471, 5479)
    box_c7_39 = (710, 720, 960, 1080)
    crops_c7_39 = [fr_c7_39[k][box_c7_39[1]:box_c7_39[3], box_c7_39[0]:box_c7_39[2]] for k in sorted(fr_c7_39)]
    raw, s4, s5_2x, mf, sp, esr, mn, mt, mcc = process_target(
        "cam7_both_people_01-48-39_f5475", fr_c7_39[5475][box_c7_39[1]:box_c7_39[3], box_c7_39[0]:box_c7_39[2]],
        crops_c7_39, anchor_idx=4, is_ir=True, dehaze_w=0.65, metrics_list=metrics_list,
        mask_xywh=(125, 175, 85, 145)
    )
    build_board("CAM7 — BOTH PEOPLE TOGETHER @ 01:48:39 (f05475) [P1 WHITE CAP + P2 DARK HEAD/PALE PANTS]", [
        ("[A] Raw Original IR", raw, (180,180,180)),
        ("[B] Conservative DCP+NLM+CLAHE", s4, (80,220,120)),
        (f"[B-MF] Masked Fusion ({mn}/{mt}, CC={mcc:.2f})", mf, (80,200,255)),
        ("[C-AI*] SPAN-Kendata x4 (UNVERIFIED)", stamp_ai_banner(sp, "AI-ESTIMATED / NOT VERIFIED"), (255,90,90)),
        ("[C-AI*] Real-ESRGAN x2 (UNVERIFIED)", stamp_ai_banner(esr, "AI-ESTIMATED / NOT VERIFIED"), (255,90,90)),
    ], os.path.join(OUT_DEL, "CAM7_BOTH_PEOPLE_01-48-39_RECONSTRUCTION.png"), tile_w=340)

    # 4. CAM7 Person 1 clearest profile @ 01:49:21 (f06525)
    print("=== TARGET 4: CAM7 Person 1 clearest profile @ 01:49:21 (f06525) ===")
    fr_c7_21 = extract_range("cam7_01-45_01-50.dav", 6520, 6532)
    box_c7_21 = (700, 680, 960, 980)
    crops_c7_21 = [fr_c7_21[k][box_c7_21[1]:box_c7_21[3], box_c7_21[0]:box_c7_21[2]] for k in sorted(fr_c7_21) if k in (6521,6523,6525,6527,6529)]
    raw, s4, s5_2x, mf, sp, esr, mn, mt, mcc = process_target(
        "cam7_p1_profile_01-49-21_f6525", fr_c7_21[6525][box_c7_21[1]:box_c7_21[3], box_c7_21[0]:box_c7_21[2]],
        crops_c7_21, anchor_idx=2, is_ir=True, dehaze_w=0.60, metrics_list=metrics_list,
        mask_xywh=(135, 145, 70, 110)
    )
    build_board("CAM7 — PERSON 1 (WHITE CAP) PROFILE @ 01:49:21 (f06525) [BY BUCKETS]", [
        ("[A] Raw Original IR", raw, (180,180,180)),
        ("[B] Conservative DCP+NLM+CLAHE", s4, (80,220,120)),
        (f"[B-MF] Masked Fusion ({mn}/{mt}, CC={mcc:.2f})", mf, (80,200,255)),
        ("[C-AI*] SPAN-Kendata x4 (UNVERIFIED)", stamp_ai_banner(sp, "AI-ESTIMATED / NOT VERIFIED"), (255,90,90)),
        ("[C-AI*] Real-ESRGAN x2 (UNVERIFIED)", stamp_ai_banner(esr, "AI-ESTIMATED / NOT VERIFIED"), (255,90,90)),
    ], os.path.join(OUT_DEL, "CAM7_PERSON1_01-49-21_RECONSTRUCTION.png"), tile_w=340)

    # 5. CAM7 Person 1 carrying white sack/bag @ 02:10:02 (f00050)
    print("=== TARGET 5: CAM7 Person 1 carrying bag @ 02:10:02 (f00050) ===")
    fr_c7_ex = extract_range("cam7_02-10_02-14.dav", 46, 54)
    box_c7_ex = (700, 740, 1020, 1070)
    crops_c7_ex = [fr_c7_ex[k][box_c7_ex[1]:box_c7_ex[3], box_c7_ex[0]:box_c7_ex[2]] for k in sorted(fr_c7_ex)]
    raw, s4, s5_2x, mf, sp, esr, mn, mt, mcc = process_target(
        "cam7_p1_exit_bag_02-10-02_f50", fr_c7_ex[50][box_c7_ex[1]:box_c7_ex[3], box_c7_ex[0]:box_c7_ex[2]],
        crops_c7_ex, anchor_idx=4, is_ir=True, dehaze_w=0.60, metrics_list=metrics_list,
        mask_xywh=(155, 165, 95, 120)
    )
    build_board("CAM7 — PERSON 1 EXIT CARRYING WHITE BAG @ 02:10:02 (f00050)", [
        ("[A] Raw Original IR", raw, (180,180,180)),
        ("[B] Conservative DCP+NLM+CLAHE", s4, (80,220,120)),
        (f"[B-MF] Masked Fusion ({mn}/{mt}, CC={mcc:.2f})", mf, (80,200,255)),
        ("[C-AI*] SPAN-Kendata x4 (UNVERIFIED)", stamp_ai_banner(sp, "AI-ESTIMATED / NOT VERIFIED"), (255,90,90)),
        ("[C-AI*] Real-ESRGAN x2 (UNVERIFIED)", stamp_ai_banner(esr, "AI-ESTIMATED / NOT VERIFIED"), (255,90,90)),
    ], os.path.join(OUT_DEL, "CAM7_PERSON1_EXIT_BAG_02-10-02_RECONSTRUCTION.png"), tile_w=340)

    # 6. CAM7 Person 1 frontal walk @ 02:10:34 (f00850)
    print("=== TARGET 6: CAM7 Person 1 frontal walk @ 02:10:34 (f00850) ===")
    fr_c7_fr = extract_range("cam7_02-10_02-14.dav", 846, 854)
    box_c7_fr = (710, 690, 960, 1020)
    crops_c7_fr = [fr_c7_fr[k][box_c7_fr[1]:box_c7_fr[3], box_c7_fr[0]:box_c7_fr[2]] for k in sorted(fr_c7_fr)]
    raw, s4, s5_2x, mf, sp, esr, mn, mt, mcc = process_target(
        "cam7_p1_frontal_02-10-34_f850", fr_c7_fr[850][box_c7_fr[1]:box_c7_fr[3], box_c7_fr[0]:box_c7_fr[2]],
        crops_c7_fr, anchor_idx=4, is_ir=True, dehaze_w=0.60, metrics_list=metrics_list,
        mask_xywh=(125, 160, 75, 125)
    )
    build_board("CAM7 — PERSON 1 FRONTAL @ 02:10:34 (f00850)", [
        ("[A] Raw Original IR", raw, (180,180,180)),
        ("[B] Conservative DCP+NLM+CLAHE", s4, (80,220,120)),
        (f"[B-MF] Masked Fusion ({mn}/{mt}, CC={mcc:.2f})", mf, (80,200,255)),
        ("[C-AI*] SPAN-Kendata x4 (UNVERIFIED)", stamp_ai_banner(sp, "AI-ESTIMATED / NOT VERIFIED"), (255,90,90)),
        ("[C-AI*] Real-ESRGAN x2 (UNVERIFIED)", stamp_ai_banner(esr, "AI-ESTIMATED / NOT VERIFIED"), (255,90,90)),
    ], os.path.join(OUT_DEL, "CAM7_PERSON1_FRONTAL_02-10-34_RECONSTRUCTION.png"), tile_w=340)

    pd.DataFrame(metrics_list).to_csv(os.path.join(PROJ, "reports", "cam1_cam7_restoration_metrics.csv"), index=False)
    print("\nALL RECONSTRUCTIONS & METRICS SAVED!", flush=True)

if __name__ == "__main__":
    main()
