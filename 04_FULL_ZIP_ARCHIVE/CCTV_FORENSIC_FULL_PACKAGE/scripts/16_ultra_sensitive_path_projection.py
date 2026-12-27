import os, json, av, cv2, numpy as np, pandas as pd
from PIL import Image, ImageDraw

PROJ = "/home/antigravity/CCTV_FORENSIC_PROJECT"
ORIG = os.path.join(PROJ, "originals")
OUT_CC = os.path.join(PROJ, "cross_camera_analysis", "path_projections")
os.makedirs(OUT_CC, exist_ok=True)

cams = ["cam1", "cam2", "cam3", "cam4", "cam5", "cam6", "cam7", "cam8"]

# For each camera, decode all I-frames in the key window 01:40 - 02:14 (every 2s),
# subtract local median image, AND build:
#   1. MAX temporal residual image (|frame[t] - median_bg| maximized over t — reveals ANY transient person even if only 6 gray-levels above shadow!)
#   2. Timestamp index map of where the max change occurred!
#   3. Also check if ANY file/camera has frozen/duplicate timestamps!
sheet = Image.new("RGB", (4*480, 2*(270+24)), (12,12,12))
dr = ImageDraw.Draw(sheet)

summary = {}
for ci, cam in enumerate(cams):
    files = sorted(f for f in os.listdir(ORIG) if f.startswith(cam + "_") and f.endswith(".dav"))
    # First inspect 01:40 - 02:05 (first 5 files = 25 min around incident; also include 02:05-02:14!)
    frames_g = []
    meta = []
    for fn in files:
        seg = fn.split("_")[1]
        hh, mm = map(int, seg.split("-"))
        c = av.open(os.path.join(ORIG, fn))
        s = c.streams.video[0]
        s.codec_context.skip_frame = "NONKEY"
        for kf, fr in enumerate(c.decode(s)):
            im = fr.to_ndarray(format="bgr24")
            g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            # 640x360 so even a small distant person is ~10-30 px tall!
            sm = cv2.resize(g, (640, 360), interpolation=cv2.INTER_AREA).astype(np.float32)
            t_tot = hh*3600 + mm*60 + kf*2
            th, rem = divmod(t_tot, 3600); tm, ts = divmod(rem, 60)
            frames_g.append(sm)
            meta.append((fn, kf, f"{th:02d}:{tm:02d}:{ts:02d}"))
        c.close()
    
    stack = np.stack(frames_g, axis=0)  # (N, 360, 640)
    # Check duplicate/frozen frame runs! (exact or near zero diff)
    diffs = np.abs(np.diff(stack, axis=0)).mean(axis=(1,2))
    zero_runs = int(np.sum(diffs < 0.05))
    
    # For cam3 exclude rotated period by computing median of first 300 frames (01:40-01:50)
    bg = np.median(stack[:300], axis=0) if cam == "cam3" else np.median(stack[::max(1,len(stack)//80)], axis=0)
    
    # Temporal residual = |frame - frame_prev| (catches moving people regardless of fog drift/global light!)
    # High-pass first (kernel 15x15) to strip smooth fog veil & auto-exposure brightness shifts!
    # Also compute raw median-subtracted max for static cams (cam2, cam5, cam6)!
    max_res = np.zeros((360, 640), dtype=np.float32)
    max_tidx = np.zeros((360, 640), dtype=np.int32)
    
    # Smooth high-pass bg
    bg_hp = bg - cv2.GaussianBlur(bg, (25, 25), 0)
    # Keep per-frame high-pass residual peak
    # Specifically ALSO check raw frame-to-frame difference (2s step) after subtracting global frame median delta!
    peak_scores = []
    for k in range(len(stack)):
        cur = stack[k]
        # Subtract global median offset (removes fog brightness bump!)
        cur_hp = cur - cv2.GaussianBlur(cur, (25, 25), 0)
        res = np.abs(cur_hp - bg_hp)
        # Exclude OSD corners
        res[0:40, 440:640] = 0
        res[320:360, 0:220] = 0
        # For cam3 skip post-attack frames (>315)
        if cam == "cam3" and k > 315:
            continue
        upd = res > max_res
        max_res[upd] = res[upd]
        max_tidx[upd] = k
        peak_scores.append((float(np.percentile(res, 99.8)), float(res.max()), meta[k][2], meta[k][0], meta[k][1]))
    
    peak_scores.sort(reverse=True)
    # Normalize & overlay amplified heatmap on bg!
    p999 = max(12.0, float(np.percentile(max_res, 99.5)))
    norm = np.clip(max_res / p999, 0, 1)
    heat = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
    bg_bgr = cv2.cvtColor(np.clip(bg,0,255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    blend = cv2.addWeighted(bg_bgr, 0.50, heat, 0.50, 0)
    cv2.imwrite(os.path.join(OUT_CC, f"{cam}_path_heatmap.png"), blend)
    
    r, col = divmod(ci, 4)
    sheet.paste(Image.fromarray(cv2.cvtColor(cv2.resize(blend, (480,270)), cv2.COLOR_BGR2RGB)), (col*480, r*294))
    dr.text((col*480+6, r*294+274), f"{cam.upper()} | p99.5={p999:.1f} | frozen={zero_runs}/{len(diffs)}", fill=(245,245,245))
    
    # Save top 5 distinct timestamps (spaced >= 6s)
    top5 = []
    for p998, mx, ts_s, fn, kf in peak_scores:
        if all(abs(int(ts_s[3:5])*60+int(ts_s[6:8]) - (int(x["ts"][3:5])*60+int(x["ts"][6:8]))) >= 6 or x["ts"][:2]!=ts_s[:2] for x in top5):
            top5.append({"ts": ts_s, "file": fn, "kf": kf, "p998": round(p998,2), "max": round(mx,1)})
        if len(top5) >= 5: break
    summary[cam] = {"total_iframes": len(stack), "near_identical_pairs": zero_runs, "p995_max_res": round(p999,2), "top5_peaks": top5}
    print(f"{cam}: iframes={len(stack)} frozen={zero_runs} p995={p999:.1f} top3={[x['ts']+'('+str(x['p998'])+')' for x in top5[:3]]}")

sheet.save(os.path.join(OUT_CC, "all8_path_projection_sheet.png"))
with open(os.path.join(OUT_CC, "all8_path_projection_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)
print("Saved all8_path_projection_sheet.png!")
