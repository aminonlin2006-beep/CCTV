import os, json, time, av, cv2, numpy as np, pandas as pd, concurrent.futures
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

PROJ = "/home/antigravity/CCTV_FORENSIC_PROJECT"
ORIG = os.path.join(PROJ, "originals")
OUT_CC = os.path.join(PROJ, "cross_camera_analysis")
OUT_SCAN = os.path.join(OUT_CC, "iframe_scan")
os.makedirs(OUT_SCAN, exist_ok=True)

def scan_camera(cam):
    t0 = time.time()
    files = sorted(f for f in os.listdir(ORIG) if f.startswith(cam + "_") and f.endswith(".dav"))
    if not files:
        return []
    
    # Pass A: Decode all I-frames (every 2.0s) for this camera (super fast!)
    frames_small = []
    meta_list = []
    for fn in files:
        p = os.path.join(ORIG, fn)
        c = av.open(p)
        s = c.streams.video[0]
        s.codec_context.skip_frame = "NONKEY"
        for i, frame in enumerate(c.decode(s)):
            arr = frame.to_ndarray(format="bgr24")
            gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
            sm = cv2.resize(gray, (320, 180), interpolation=cv2.INTER_AREA).astype(np.float32)
            # Zero out OSD corners (top-right timestamp & bottom-left camera label)
            frames_small.append(sm)
            meta_list.append((fn, i, frame.pts, float(sm.mean()), float(sm.std())))
        c.close()
    
    if not frames_small:
        return []
    
    stack = np.stack(frames_small, axis=0)  # (N, 180, 320)
    # Build camera-specific median background from stack (robust to moving people!)
    # Subsample up to 120 frames evenly for fast median
    step = max(1, len(stack) // 120)
    bg = np.median(stack[::step], axis=0)
    # Mask OSD corners
    osd_mask = np.ones((180, 320), dtype=np.float32)
    osd_mask[0:22, 220:320] = 0
    osd_mask[158:180, 0:110] = 0
    
    # Precompute background high-pass & gradient (fog-invariant!)
    bg_hp = bg - cv2.GaussianBlur(bg, (19, 19), 0)
    bg_gx = cv2.Sobel(bg, cv2.CV_32F, 1, 0, ksize=3)
    bg_gy = cv2.Sobel(bg, cv2.CV_32F, 0, 1, ksize=3)
    bg_gmag = np.hypot(bg_gx, bg_gy)
    
    rows = []
    for k, (sm, (fn, kf_idx, pts, mean_l, std_l)) in enumerate(zip(frames_small, meta_list)):
        # 1. Temporal delta from previous I-frame (catches transient people/cars/doors immediately!)
        if k > 0:
            td = np.abs(sm - frames_small[k-1]) * osd_mask
            td_mad = float(td.mean())
            td_frac = float((td > 22.0).mean())
            td_p99 = float(np.percentile(td, 99.5))
            # Largest connected blob in temporal diff (catches compact moving person even in heavy fog!)
            tmask = (td > 20.0).astype(np.uint8)
            tmask = cv2.morphologyEx(tmask, cv2.MORPH_OPEN, np.ones((2,2), np.uint8))
            tmask = cv2.dilate(tmask, np.ones((3,3), np.uint8), iterations=1)
            nl, _, stats, _ = cv2.connectedComponentsWithStats(tmask, connectivity=8)
            td_max_blob = 0
            td_box = (0,0,0,0)
            for lbl in range(1, nl):
                a = int(stats[lbl, cv2.CC_STAT_AREA])
                if a > td_max_blob:
                    td_max_blob = a
                    td_box = (int(stats[lbl, cv2.CC_STAT_LEFT])*6, int(stats[lbl, cv2.CC_STAT_TOP])*6,
                              int(stats[lbl, cv2.CC_STAT_WIDTH])*6, int(stats[lbl, cv2.CC_STAT_HEIGHT])*6)
        else:
            td_mad, td_frac, td_p99, td_max_blob, td_box = 0.0, 0.0, 0.0, 0, (0,0,0,0)
            
        # 2. High-pass vs camera median background (catches stationary person standing/crouching!)
        hp = sm - cv2.GaussianBlur(sm, (19, 19), 0)
        hp_d = np.abs(hp - bg_hp) * osd_mask
        hp_mean = float(hp_d.mean())
        hp_frac = float((hp_d > 16.0).mean())
        
        # 3. New edges vs background (catches crisp new silhouette!)
        gx = cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3)
        ne = np.maximum(0.0, np.hypot(gx, gy) - bg_gmag * 1.15 - 15.0) * osd_mask
        ne_mean = float(ne.mean())
        
        # Combined anomaly score (relative to camera's median will be computed after)
        approx_sec = kf_idx * 2.0
        # Parse segment start minute e.g. cam1_01-40_01-45.dav
        seg = fn.split("_")[1] # "01-40"
        hh, mm = map(int, seg.split("-"))
        abs_min = hh * 60 + mm + approx_sec / 60.0
        mm_tot, ss_tot = divmod(int(round(abs_min * 60)), 60)
        hh_tot, mm_tot = divmod(mm_tot, 60)
        ts_label = f"{hh_tot:02d}:{mm_tot:02d}:{ss_tot:02d}"
        
        rows.append({
            "camera": cam,
            "file": fn,
            "kf_idx": kf_idx,
            "est_frame_idx": kf_idx * 50,
            "est_ts": ts_label,
            "pts": pts,
            "mean_luma": round(mean_l, 2),
            "std_luma": round(std_l, 2),
            "td_mad": round(td_mad, 3),
            "td_frac": round(td_frac, 5),
            "td_p995": round(td_p99, 2),
            "td_max_blob": td_max_blob,
            "bx": td_box[0], "by": td_box[1], "bw": td_box[2], "bh": td_box[3],
            "hp_bg_diff": round(hp_mean, 3),
            "hp_bg_frac": round(hp_frac, 5),
            "new_edge_mean": round(ne_mean, 3),
        })
    print(f"  {cam}: scanned {len(files)} files ({len(rows)} I-frames) in {time.time()-t0:.1f}s")
    return rows

all_rows = []
t_all = time.time()
cams = [f"cam{i}" for i in range(1, 9)]
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    for res in ex.map(scan_camera, cams):
        all_rows.extend(res)

df = pd.DataFrame(all_rows)
# Compute per-camera z-score / robust score for temporal & structural anomalies
def robust_z(s):
    med = s.median()
    mad = np.median(np.abs(s - med)) * 1.4826
    return (s - med) / max(mad, 1e-4)

df["td_z"] = df.groupby("camera")["td_frac"].transform(robust_z)
df["ne_z"] = df.groupby("camera")["new_edge_mean"].transform(robust_z)
df["hp_z"] = df.groupby("camera")["hp_bg_frac"].transform(robust_z)
df["blob_z"] = df.groupby("camera")["td_max_blob"].transform(robust_z)
df["event_score"] = (df["td_frac"]*100 + df["hp_bg_frac"]*80 + df["new_edge_mean"]*5 + df["td_max_blob"]/400.0).round(3)

out_csv = os.path.join(OUT_CC, "all8_cameras_iframe_scan.csv")
df.to_csv(out_csv, index=False)
print(f"\nDONE! Scanned {len(df)} I-frames across 8 cameras in {time.time()-t_all:.1f}s -> {out_csv}")

# Summarize top events per camera!
print("\n=== PER-CAMERA ACTIVITY SUMMARY ===")
print(df.groupby("camera").agg(
    iframes=("kf_idx", "count"),
    med_td_frac=("td_frac", "median"),
    max_td_frac=("td_frac", "max"),
    max_blob=("td_max_blob", "max"),
    max_ne=("new_edge_mean", "max"),
    max_hp_frac=("hp_bg_frac", "max"),
).round(4).to_string())

print("\n=== TOP 35 HIGHEST-SCORE EVENTS ACROSS ALL 8 CAMERAS (spaced >= 6s per cam) ===")
top_events = []
for cam in cams:
    sub = df[df["camera"] == cam].sort_values("td_max_blob", ascending=False)
    cam_picks = []
    for _, r in sub.iterrows():
        if all(not (p["file"] == r["file"] and abs(p["kf_idx"] - r["kf_idx"]) < 4) for p in cam_picks):
            cam_picks.append(r.to_dict())
        if len(cam_picks) >= 4:
            break
    top_events.extend(cam_picks)

top_df = pd.DataFrame(top_events).sort_values(["camera", "td_max_blob"], ascending=[True, False])
print(top_df[["camera", "file", "est_frame_idx", "est_ts", "td_mad", "td_frac", "td_max_blob", "new_edge_mean", "hp_bg_frac", "bx", "by", "bw", "bh"]].to_string(index=False))

# Plot 8-camera synchronized motion timeline!
fig, axes = plt.subplots(8, 1, figsize=(16, 18), sharex=True)
for idx, cam in enumerate(cams):
    sub = df[df["camera"] == cam].copy()
    # Convert est_ts HH:MM:SS to minutes since 01:40:00
    def to_min(s):
        hh, mm, ss = map(int, s.split(":"))
        return (hh*60 + mm + ss/60.0) - 100.0
    sub["t_min"] = sub["est_ts"].apply(to_min)
    sub = sub.sort_values("t_min")
    axes[idx].plot(sub["t_min"], sub["td_frac"]*100, lw=0.8, color="#1f77b4", label=f"{cam.upper()} temp diff %")
    axes[idx].plot(sub["t_min"], sub["hp_bg_frac"]*100, lw=0.7, color="#d62728", alpha=0.8, label="hp vs bg %")
    axes[idx].set_ylabel(cam.upper())
    axes[idx].legend(loc="upper right", fontsize=8)
    axes[idx].grid(alpha=0.3)
axes[0].set_title("ALL 8 CAMERAS (01:40:00Z – 02:14:00Z) — Synchronized I-Frame Activity & Fog-Invariant Foreground Timeline")
axes[-1].set_xlabel("Minutes since 2026-12-23T01:40:00Z")
plt.tight_layout()
plt.savefig(os.path.join(OUT_CC, "all8_cameras_activity_timeline.png"), dpi=140)

# Extract the top 3 distinct-blob frames per camera (24 tiles total) into a visual contact sheet!
def extract_kf(file_name, kf_idx):
    c = av.open(os.path.join(ORIG, file_name))
    s = c.streams.video[0]
    s.codec_context.skip_frame = "NONKEY"
    img = None
    for i, fr in enumerate(c.decode(s)):
        if i == kf_idx:
            img = fr.to_ndarray(format="bgr24")
            break
    c.close()
    return img

cols, rows_n = 4, 8
sheet = Image.new("RGB", (cols*420, rows_n*(236+22)), (12, 12, 12))
dr = ImageDraw.Draw(sheet)
for r_idx, cam in enumerate(cams):
    csub = top_df[top_df["camera"] == cam].head(4)
    for c_idx, (_, ev) in enumerate(csub.iterrows()):
        im = extract_kf(ev["file"], int(ev["kf_idx"]))
        if im is None: continue
        # Save full-res candidate
        out_p = os.path.join(OUT_SCAN, f"{cam}_{ev['est_ts'].replace(':','-')}_f{int(ev['est_frame_idx']):05d}_blob{int(ev['td_max_blob'])}.png")
        cv2.imwrite(out_p, im)
        vis = im.copy()
        if int(ev["bw"]) > 0 and int(ev["bh"]) > 0:
            cv2.rectangle(vis, (int(ev["bx"]), int(ev["by"])), (int(ev["bx"]+ev["bw"]), int(ev["by"]+ev["bh"])), (0,255,0), 3)
        th = Image.fromarray(cv2.cvtColor(cv2.resize(vis, (420, 236)), cv2.COLOR_BGR2RGB))
        sheet.paste(th, (c_idx*420, r_idx*258))
        dr.text((c_idx*420+5, r_idx*258+238), f"{cam.upper()} {ev['est_ts']} b={int(ev['td_max_blob'])} ne={ev['new_edge_mean']}", fill=(235,235,235))
sheet.save(os.path.join(OUT_CC, "all8_top_events_contact_sheet.png"))
print("Saved all8_top_events_contact_sheet.png and all8_cameras_activity_timeline.png!")
EOF
