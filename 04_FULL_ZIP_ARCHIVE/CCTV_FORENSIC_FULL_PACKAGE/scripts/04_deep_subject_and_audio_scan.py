import os, json, time, subprocess, av, cv2, numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

PROJ = "/home/antigravity/CCTV_FORENSIC_PROJECT"
ORIG = os.path.join(PROJ, "originals")
OUT_QA = os.path.join(PROJ, "quality_analysis")
OUT_SUBJ = os.path.join(PROJ, "extracted_frames", "camera_01", "localized_events")
os.makedirs(OUT_SUBJ, exist_ok=True)

files = ["cam1_01-50_01-55.dav", "cam1_01-55_02-00.dav"]

# === PART 1: AUDIO ENERGY / ACTIVITY FORENSIC SCAN ===
print("=== AUDIO FORENSIC SCAN ===")
audio_stats = {}
for fn in files:
    wav_path = os.path.join(PROJ, "metadata", f"{fn}.wav")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", os.path.join(ORIG, fn), "-map", "0:a:0", "-ac", "1", "-ar", "8000", wav_path], check=True)
    import wave
    with wave.open(wav_path, "rb") as wf:
        sr = wf.getframerate()
        n = wf.getnframes()
        raw = np.frombuffer(wf.readframes(n), dtype=np.int16).astype(np.float32)
    rms_per_s = []
    for s in range(len(raw) // sr):
        seg = raw[s*sr:(s+1)*sr]
        rms_per_s.append(float(np.sqrt(np.mean(seg**2))))
    peak = float(np.max(np.abs(raw)))
    audio_stats[fn] = {
        "sample_rate": sr,
        "duration_s": round(n / sr, 2),
        "global_rms": round(float(np.sqrt(np.mean(raw**2))), 2),
        "peak_abs_int16": round(peak, 1),
        "unique_sample_values": int(len(np.unique(raw))),
        "max_1s_rms": round(float(max(rms_per_s)) if rms_per_s else 0.0, 2),
        "min_1s_rms": round(float(min(rms_per_s)) if rms_per_s else 0.0, 2),
        "median_1s_rms": round(float(np.median(rms_per_s)) if rms_per_s else 0.0, 2),
        "top_5_loud_seconds": [
            {"rel_s": int(i), "rms": round(rms_per_s[i], 2)}
            for i in np.argsort(rms_per_s)[-5:][::-1]
        ],
    }
    print(fn, json.dumps(audio_stats[fn], indent=2))
with open(os.path.join(OUT_QA, "audio_forensic_stats.json"), "w") as f:
    json.dump(audio_stats, f, indent=2)

# === PART 2: LOCALIZED FOREGROUND OBJECT SCAN (ALL 15,000 FRAMES -> 5Hz MOG2 + 2-frame diff sharpness!) ===
# Note: Fog/mist changes LOW spatial frequencies smoothly; a person/animal/car creates HIGH-FREQUENCY localized silhouette changes!
# We compute a 1-second-lag frame difference on high-pass filtered 320x180 images (also check gate & lower walkway & left yard!)
# Also build a true static background from median of 20 clear frames in t=0..100s!
print("\n=== BUILDING CLEAR REFERENCE & SCANNING 5Hz (3,000 frames) ===")
ref_frames = []
c0 = av.open(os.path.join(ORIG, files[0]))
s0 = c0.streams.video[0]
for i, frame in enumerate(c0.decode(s0)):
    if i in {0, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1200, 1400, 1600, 1800, 2000}:
        g = cv2.cvtColor(frame.to_ndarray(format="bgr24"), cv2.COLOR_BGR2GRAY)
        ref_frames.append(cv2.resize(g, (480, 270), interpolation=cv2.INTER_AREA).astype(np.float32))
    if i > 2000:
        break
c0.close()
ref_med = np.median(np.stack(ref_frames, axis=0), axis=0)
# High-pass reference + gradient magnitude reference
ref_hp = ref_med - cv2.GaussianBlur(ref_med, (21, 21), 0)
ref_gx = cv2.Sobel(ref_med, cv2.CV_32F, 1, 0, ksize=3)
ref_gy = cv2.Sobel(ref_med, cv2.CV_32F, 0, 1, ksize=3)
ref_gmag = np.sqrt(ref_gx**2 + ref_gy**2)

rows = []
t0 = time.time()
for clip_idx, fn in enumerate(files):
    c = av.open(os.path.join(ORIG, fn))
    s = c.streams.video[0]
    fidx = 0
    for frame in c.decode(s):
        if fidx % 5 == 0: # 5 Hz = 3,000 frames across 10 min
            img = frame.to_ndarray(format="bgr24")
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            sm = cv2.resize(gray, (480, 270), interpolation=cv2.INTER_AREA).astype(np.float32)
            # Normalize contrast by local std to be invariant to uniform fog attenuation!
            # Better: look for NEW edges not in static clear background!
            # Fog ONLY attenuates existing edges (cur_gmag < ref_gmag). A NEW object (person/car/cat) CREATES new edges (cur_gmag >> ref_gmag)!
            gx = cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3)
            gmag = np.sqrt(gx**2 + gy**2)
            new_edge = np.maximum(0.0, gmag - ref_gmag * 1.15 - 12.0)
            # Mask OSD corners
            new_edge[0:30, 340:480] = 0
            new_edge[240:270, 0:150] = 0
            # Mask far right window/frame edge (1 px border noise)
            new_edge[:, 470:] = 0
            new_edge[:, :5] = 0
            new_edge[:5, :] = 0
            new_edge[265:, :] = 0
            # Also exclude tree foliage wind sway at top/left? Keep separately:
            # Zones:
            # 1. Walkway + Right Courtyard: x=200..470, y=50..265
            # 2. Gate Alcove: x=360..465, y=30..135
            # 3. Left Yard / Path: x=10..200, y=90..265
            walk_e = new_edge[50:265, 200:470]
            gate_e = new_edge[30:135, 360:465]
            left_e = new_edge[90:265, 10:200]
            
            # Find largest connected component of new edges (dilated slightly to merge a person silhouette)
            mask = (new_edge > 18.0).astype(np.uint8)
            mask = cv2.dilate(mask, np.ones((3,3), np.uint8), iterations=2)
            num_l, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
            max_blob_area = 0
            max_blob_box = (0,0,0,0)
            for lbl in range(1, num_l):
                area = int(stats[lbl, cv2.CC_STAT_AREA])
                if area > max_blob_area:
                    max_blob_area = area
                    max_blob_box = (int(stats[lbl, cv2.CC_STAT_LEFT])*4,
                                    int(stats[lbl, cv2.CC_STAT_TOP])*4,
                                    int(stats[lbl, cv2.CC_STAT_WIDTH])*4,
                                    int(stats[lbl, cv2.CC_STAT_HEIGHT])*4)
            
            rows.append({
                "file": fn,
                "clip_idx": clip_idx,
                "frame_idx": fidx,
                "global_s": round(clip_idx * 300.0 + fidx / 25.0, 2),
                "total_new_edge": round(float(new_edge.mean()), 4),
                "walk_new_edge": round(float(walk_e.mean()), 4),
                "gate_new_edge": round(float(gate_e.mean()), 4),
                "left_new_edge": round(float(left_e.mean()), 4),
                "max_blob_area_480": max_blob_area,
                "blob_x": max_blob_box[0],
                "blob_y": max_blob_box[1],
                "blob_w": max_blob_box[2],
                "blob_h": max_blob_box[3],
            })
        fidx += 1
    c.close()
    print(f"New-edge scan done for {fn} in {time.time()-t0:.1f}s")

edf = pd.DataFrame(rows)
edf.to_csv(os.path.join(OUT_QA, "new_edge_object_scan_5hz.csv"), index=False)

print("\n=== NEW-EDGE SCAN SUMMARY ===")
print(edf[["total_new_edge", "walk_new_edge", "gate_new_edge", "left_new_edge", "max_blob_area_480"]].describe().to_string())

print("\n=== TOP 15 LARGEST NEW-EDGE BLOB FRAMES ===")
top_blobs = edf.sort_values("max_blob_area_480", ascending=False).head(15)
print(top_blobs.to_string(index=False))

print("\n=== TOP 15 WALKWAY NEW-EDGE FRAMES ===")
top_walk = edf.sort_values("walk_new_edge", ascending=False).head(15)
print(top_walk.to_string(index=False))

print("\n=== TOP 15 GATE NEW-EDGE FRAMES ===")
top_gate = edf.sort_values("gate_new_edge", ascending=False).head(15)
print(top_gate.to_string(index=False))

# Extract top distinct moments (spaced >= 5s apart) for visual inspection!
picked = []
for _, r in pd.concat([top_blobs, top_walk, top_gate]).sort_values("max_blob_area_480", ascending=False).iterrows():
    gs = float(r["global_s"])
    if all(abs(gs - p["global_s"]) >= 5.0 for p in picked):
        picked.append(r.to_dict())
    if len(picked) >= 12:
        break

# Extract those exact frames and draw detected blob box on contact sheet
picked_by_file = {}
for p in picked:
    picked_by_file.setdefault(p["file"], []).append(p)

saved_thumbs = []
for fn, plist in picked_by_file.items():
    want = {int(p["frame_idx"]): p for p in plist}
    c = av.open(os.path.join(ORIG, fn))
    s = c.streams.video[0]
    fidx = 0
    max_w = max(want.keys())
    for frame in c.decode(s):
        if fidx in want:
            p = want[fidx]
            img = frame.to_ndarray(format="bgr24")
            out_name = f"g{p['global_s']:06.2f}s_{fn[:-4]}_f{fidx:05d}_blob{int(p['max_blob_area_480'])}.png"
            cv2.imwrite(os.path.join(OUT_SUBJ, out_name), img)
            vis = img.copy()
            x,y,w,h = int(p["blob_x"]), int(p["blob_y"]), int(p["blob_w"]), int(p["blob_h"])
            if w > 0 and h > 0:
                cv2.rectangle(vis, (x,y), (x+w,y+h), (0,255,0), 3)
            saved_thumbs.append((out_name, cv2.cvtColor(cv2.resize(vis, (480, 270)), cv2.COLOR_BGR2RGB)))
        if fidx >= max_w:
            break
        fidx += 1
    c.close()

saved_thumbs.sort(key=lambda x: x[0])
if saved_thumbs:
    cols = 4
    rows_n = (len(saved_thumbs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols*480, rows_n*294), (15,15,15))
    dr = ImageDraw.Draw(sheet)
    for i, (nm, arr) in enumerate(saved_thumbs):
        r, col = divmod(i, cols)
        sheet.paste(Image.fromarray(arr), (col*480, r*294))
        dr.text((col*480+6, r*294+274), nm[:52], fill=(235,235,235))
    sheet.save(os.path.join(OUT_QA, "new_edge_candidates_sheet.png"))

# Plot new-edge timeline
fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
axes[0].plot(edf["global_s"], edf["walk_new_edge"], lw=0.7, color="#d62728", label="Walkway new edges")
axes[0].plot(edf["global_s"], edf["gate_new_edge"], lw=0.7, color="#9467bd", alpha=0.8, label="Gate alcove new edges")
axes[0].axvline(300, color="k", ls="--", alpha=0.4)
axes[0].set_ylabel("Mean New Edge Mag")
axes[0].set_title("Fog-Invariant New-Edge Object Detection Timeline (5 Hz across 10 min)")
axes[0].legend(loc="upper right")
axes[0].grid(alpha=0.3)

axes[1].plot(edf["global_s"], edf["left_new_edge"], lw=0.7, color="#2ca02c", label="Left yard / tree new edges")
axes[1].axvline(300, color="k", ls="--", alpha=0.4)
axes[1].set_ylabel("Mean New Edge Mag")
axes[1].legend(loc="upper right")
axes[1].grid(alpha=0.3)

axes[2].plot(edf["global_s"], edf["max_blob_area_480"], lw=0.7, color="#1f77b4", label="Max new-edge blob area (px @ 480×270)")
axes[2].axvline(300, color="k", ls="--", alpha=0.4)
axes[2].set_ylabel("Blob Area (px)")
axes[2].set_xlabel("Elapsed time since 2026-12-23T01:50:00Z (seconds)")
axes[2].legend(loc="upper right")
axes[2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT_QA, "new_edge_timeline.png"), dpi=150)
print("DONE!")
