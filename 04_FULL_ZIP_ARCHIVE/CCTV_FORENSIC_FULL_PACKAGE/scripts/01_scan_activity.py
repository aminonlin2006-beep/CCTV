import os, json, time, av, cv2, numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJ = "/home/antigravity/CCTV_FORENSIC_PROJECT"
ORIG = os.path.join(PROJ, "originals")
OUT_QA = os.path.join(PROJ, "quality_analysis")
OUT_SAMPLES = os.path.join(PROJ, "extracted_frames", "camera_01", "overview_samples")
os.makedirs(OUT_QA, exist_ok=True)
os.makedirs(OUT_SAMPLES, exist_ok=True)

files = ["cam1_01-50_01-55.dav", "cam1_01-55_02-00.dav"]
all_rows = []
dup_summary = {}

t_start = time.time()
for clip_idx, fn in enumerate(files):
    path = os.path.join(ORIG, fn)
    container = av.open(path)
    stream = container.streams.video[0]
    stream.thread_type = "AUTO"
    
    prev_small = None
    prev_exact = None
    dup_count = 0
    near_dup_count = 0
    sampled = []
    
    # Scan EVERY frame at low res (320x180) for motion, exact duplicate, brightness!
    # Also save 1 overview full-res frame every 30s
    fidx = 0
    for frame in container.decode(stream):
        img = frame.to_ndarray(format="bgr24")
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (320, 180), interpolation=cv2.INTER_AREA)
        
        if prev_small is not None:
            diff = np.abs(small.astype(np.float32) - prev_small.astype(np.float32))
            mad = float(diff.mean())
            p99 = float(np.percentile(diff, 99))
            active_frac = float((diff > 18.0).mean())
            # Exact / near duplicate check
            if mad < 0.001:
                dup_count += 1
            elif mad < 0.15:
                near_dup_count += 1
        else:
            mad, p99, active_frac = 0.0, 0.0, 0.0
        
        # Saturation / color check (is it IR night monochrome or color?)
        mean_luma = float(small.mean())
        std_luma = float(small.std())
        
        # Compute every 25 frames (1 Hz) full-res sharpness + color diff
        if fidx % 25 == 0:
            b, g, r = cv2.split(cv2.resize(img, (320, 180)))
            color_diff = float((np.abs(r.astype(np.float32)-g.astype(np.float32)).mean() +
                                np.abs(g.astype(np.float32)-b.astype(np.float32)).mean()) / 2.0)
            lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        else:
            color_diff = np.nan
            lap_var = np.nan
            
        rel_s = fidx / 25.0
        global_s = clip_idx * 300.0 + rel_s
        pts = frame.pts
        
        all_rows.append({
            "file": fn,
            "clip_idx": clip_idx,
            "frame_idx": fidx,
            "rel_s": round(rel_s, 3),
            "global_s": round(global_s, 3),
            "pts": pts,
            "mad_motion": round(mad, 4),
            "p99_motion": round(p99, 2),
            "active_frac": round(active_frac, 5),
            "mean_luma": round(mean_luma, 2),
            "std_luma": round(std_luma, 2),
            "color_diff": round(color_diff, 3) if not np.isnan(color_diff) else "",
            "lap_var_full": round(lap_var, 2) if not np.isnan(lap_var) else "",
        })
        
        # Save sample full-res frames every 60s
        if fidx % 1500 == 0:
            out_p = os.path.join(OUT_SAMPLES, f"{fn[:-4]}_f{fidx:05d}_t{int(rel_s):03d}s.png")
            cv2.imwrite(out_p, img)
            
        prev_small = small
        fidx += 1
        
    container.close()
    dup_summary[fn] = {
        "total_decoded_frames": fidx,
        "exact_dup_frames_mad_lt_0.001": dup_count,
        "near_dup_frames_mad_lt_0.15": near_dup_count,
    }
    print(f"Scanned {fn}: {fidx} frames in {time.time()-t_start:.1f}s (exact dups: {dup_count}, near dups: {near_dup_count})")

df = pd.DataFrame(all_rows)
df.to_csv(os.path.join(OUT_QA, "full_frame_motion_scan.csv"), index=False)

# Aggregate per-second motion to locate event intervals
df["sec_bin"] = df["global_s"].astype(int)
sec = df.groupby(["file", "sec_bin"]).agg(
    mean_mad=("mad_motion", "mean"),
    max_mad=("mad_motion", "max"),
    max_p99=("p99_motion", "max"),
    max_active_frac=("active_frac", "max"),
    mean_luma=("mean_luma", "mean"),
).reset_index()
sec.to_csv(os.path.join(OUT_QA, "per_second_activity.csv"), index=False)

# Threshold for significant motion (above baseline noise floor)
med_mad = float(sec["mean_mad"].median())
mad_std = float(np.median(np.abs(sec["mean_mad"] - med_mad)) * 1.4826)
thresh_p99 = max(25.0, float(sec["max_p99"].median() + 4 * max(1.0, sec["max_p99"].std()*0.25)))
thresh_active = max(0.002, float(sec["max_active_frac"].median() + 0.003))

sec["is_active"] = (sec["max_active_frac"] > thresh_active) | (sec["max_p99"] > 35.0)
active_secs = sec[sec["is_active"]].sort_values("sec_bin")

# Group contiguous active seconds into event windows (gap <= 3s merged)
windows = []
if len(active_secs) > 0:
    cur_start = int(active_secs["sec_bin"].iloc[0])
    cur_end = cur_start
    cur_file = str(active_secs["file"].iloc[0])
    cur_peak_mad = float(active_secs["max_mad"].iloc[0])
    cur_peak_af = float(active_secs["max_active_frac"].iloc[0])
    cur_peak_p99 = float(active_secs["max_p99"].iloc[0])
    for _, row in active_secs.iloc[1:].iterrows():
        s = int(row["sec_bin"])
        if s <= cur_end + 3 and str(row["file"]) == cur_file:
            cur_end = s
            cur_peak_mad = max(cur_peak_mad, float(row["max_mad"]))
            cur_peak_af = max(cur_peak_af, float(row["max_active_frac"]))
            cur_peak_p99 = max(cur_peak_p99, float(row["max_p99"]))
        else:
            windows.append({
                "file": cur_file,
                "global_start_s": cur_start,
                "global_end_s": cur_end + 1,
                "duration_s": (cur_end + 1) - cur_start,
                "peak_mad": round(cur_peak_mad, 3),
                "peak_p99": round(cur_peak_p99, 2),
                "peak_active_frac": round(cur_peak_af, 5),
            })
            cur_start = s
            cur_end = s
            cur_file = str(row["file"])
            cur_peak_mad = float(row["max_mad"])
            cur_peak_af = float(row["max_active_frac"])
            cur_peak_p99 = float(row["max_p99"])
    windows.append({
        "file": cur_file,
        "global_start_s": cur_start,
        "global_end_s": cur_end + 1,
        "duration_s": (cur_end + 1) - cur_start,
        "peak_mad": round(cur_peak_mad, 3),
        "peak_p99": round(cur_peak_p99, 2),
        "peak_active_frac": round(cur_peak_af, 5),
    })

color_vals = pd.to_numeric(df["color_diff"], errors="coerce").dropna()
summary = {
    "scan_elapsed_s": round(time.time() - t_start, 2),
    "duplicates": dup_summary,
    "mean_luma_overall": round(float(df["mean_luma"].mean()), 2),
    "std_luma_overall": round(float(df["std_luma"].mean()), 2),
    "mean_color_diff": round(float(color_vals.mean()), 3),
    "is_likely_ir_grayscale": bool(color_vals.mean() < 2.0),
    "baseline_mad_median": round(med_mad, 4),
    "baseline_p99_median": round(float(sec["max_p99"].median()), 2),
    "baseline_active_frac_median": round(float(sec["max_active_frac"].median()), 5),
    "active_seconds_count": int(len(active_secs)),
    "top_10_motion_seconds": sec.sort_values("max_active_frac", ascending=False).head(10).to_dict(orient="records"),
    "event_windows": windows,
}
with open(os.path.join(OUT_QA, "motion_scan_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)

# Plot motion timeline
fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
axes[0].plot(sec["sec_bin"], sec["max_mad"], lw=0.9, color="#1f77b4", label="Max MAD motion")
axes[0].axvline(300, color="red", ls="--", alpha=0.6, label="File boundary (01:55:00)")
axes[0].set_ylabel("MAD (0-255)")
axes[0].set_title("cam1_01-50_02-00 (10 min, 15,000 frames) — Full Timeline Motion & Luminance Scan")
axes[0].legend(loc="upper right")
axes[0].grid(alpha=0.3)

axes[1].plot(sec["sec_bin"], sec["max_active_frac"]*100, lw=0.9, color="#ff7f0e", label="Max active pixels (diff>18) %")
axes[1].axvline(300, color="red", ls="--", alpha=0.6)
axes[1].set_ylabel("Active Pixels (%)")
axes[1].legend(loc="upper right")
axes[1].grid(alpha=0.3)

axes[2].plot(sec["sec_bin"], sec["mean_luma"], lw=0.9, color="#2ca02c", label="Mean luminance")
axes[2].axvline(300, color="red", ls="--", alpha=0.6)
axes[2].set_ylabel("Luminance (0-255)")
axes[2].set_xlabel("Elapsed time since 2026-12-23T01:50:00Z (seconds)")
axes[2].legend(loc="upper right")
axes[2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT_QA, "motion_timeline.png"), dpi=150)
print(json.dumps(summary, indent=2))
