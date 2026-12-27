import os, subprocess, concurrent.futures, numpy as np, pandas as pd

PROJ = "/home/antigravity/CCTV_FORENSIC_PROJECT"
ORIG = os.path.join(PROJ, "originals")
OUT_CC = os.path.join(PROJ, "cross_camera_analysis")

files = sorted(f for f in os.listdir(ORIG) if f.endswith(".dav"))

def probe_file(fn):
    p = os.path.join(ORIG, fn)
    cam = fn.split("_")[0]
    seg = fn.split("_")[1]
    hh, mm = map(int, seg.split("-"))
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "packet=size,flags", "-of", "csv=p=0", p],
        capture_output=True, text=True
    )
    if proc.returncode != 0:
        return None
    sizes = []
    is_k = []
    for line in proc.stdout.splitlines():
        parts = line.split(",")
        if len(parts) < 2: continue
        try:
            sizes.append(int(parts[0]))
            is_k.append("K" in parts[1])
        except:
            pass
    if not sizes:
        return None
    arr = np.array(sizes, dtype=np.float32)
    km = np.array(is_k, dtype=bool)
    p_arr = arr[~km]
    p_med = float(np.median(p_arr)) if len(p_arr) else 0
    p_p99 = float(np.percentile(p_arr, 99)) if len(p_arr) else 0
    p_max = float(p_arr.max()) if len(p_arr) else 0
    # Find top P-frame burst indices
    p_idx = np.where(~km)[0]
    top_local = p_idx[np.argsort(arr[p_idx])[-5:][::-1]] if len(p_idx) else []
    bursts = []
    for fi in top_local:
        t_tot = hh*3600 + mm*60 + fi/25.0
        th, rem = divmod(int(t_tot), 3600); tm, ts = divmod(rem, 60)
        bursts.append((f"{th:02d}:{tm:02d}:{ts:02d}", int(fi), int(arr[fi])))
    return {
        "camera": cam, "file": fn, "frames": len(arr),
        "p_med": round(p_med, 0), "p_p99": round(p_p99, 0), "p_max": round(p_max, 0),
        "ratio_max_med": round(p_max / max(p_med, 1), 2),
        "top_pframe_bursts": bursts,
    }

rows = []
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    for r in ex.map(probe_file, files):
        if r: rows.append(r)

df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT_CC, "all56_pframe_bitrate_scan.csv"), index=False)
print("=== TOP P-FRAME SIZE SPIKES PER CAMERA (across ALL ~408,000 frames @ 25 FPS!) ===")
for cam in [f"cam{i}" for i in range(1, 9)]:
    sub = df[df["camera"] == cam].sort_values("ratio_max_med", ascending=False)
    print(f"\n--- {cam.upper()} (median P-frame={sub['p_med'].median():.0f} B) ---")
    for _, r in sub.head(3).iterrows():
        print(f"  {r['file']}: p_med={r['p_med']:.0f} p99={r['p_p99']:.0f} p_max={r['p_max']:.0f} ({r['ratio_max_med']:.2f}x) -> {r['top_pframe_bursts'][:3]}")
