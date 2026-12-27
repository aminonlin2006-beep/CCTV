import os, json, subprocess, wave, concurrent.futures, numpy as np, pandas as pd

PROJ = "/home/antigravity/CCTV_FORENSIC_PROJECT"
ORIG = os.path.join(PROJ, "originals")
OUT_CC = os.path.join(PROJ, "cross_camera_analysis")

files = sorted(f for f in os.listdir(ORIG) if f.endswith(".dav"))
def scan_audio(fn):
    p = os.path.join(ORIG, fn)
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", p, "-map", "0:a:0", "-ac", "1", "-ar", "8000", "-f", "s16le", "-"],
        capture_output=True
    )
    if proc.returncode != 0 or not proc.stdout:
        return None
    raw = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32)
    sr = 8000
    n_sec = len(raw) // sr
    cam = fn.split("_")[0]
    seg = fn.split("_")[1]
    hh, mm = map(int, seg.split("-"))
    rows = []
    for s in range(n_sec):
        seg_a = raw[s*sr:(s+1)*sr]
        rms = float(np.sqrt(np.mean(seg_a**2)))
        pk = float(np.max(np.abs(seg_a)))
        t_tot = hh*3600 + mm*60 + s
        th, rem = divmod(t_tot, 3600)
        tm, ts = divmod(rem, 60)
        rows.append({"camera": cam, "file": fn, "rel_s": s, "ts": f"{th:02d}:{tm:02d}:{ts:02d}", "rms": round(rms, 2), "peak": round(pk, 1)})
    return rows

all_r = []
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    for res in ex.map(scan_audio, files):
        if res: all_r.extend(res)

df = pd.DataFrame(all_r)
df.to_csv(os.path.join(OUT_CC, "all56_audio_rms_1hz.csv"), index=False)
print(f"Scanned audio across {df['file'].nunique()} files ({len(df)} seconds).")
print("\n=== PER-CAMERA AUDIO SUMMARY ===")
print(df.groupby("camera").agg(med_rms=("rms","median"), p95_rms=("rms", lambda s: round(np.percentile(s,95),1)), max_rms=("rms","max"), max_peak=("peak","max")).to_string())
print("\n=== TOP 20 LOUDEST MOMENTS PER ACTIVE CAMERA (cam1, cam2, cam3, cam5, cam6) ===")
for cam in ["cam1","cam2","cam3","cam4","cam5","cam6","cam7","cam8"]:
    sub = df[df["camera"]==cam]
    if sub["max_rms"].iloc[0] if "max_rms" in sub else sub["rms"].max() > 150:
        top = sub.sort_values("rms", ascending=False).head(5)
        print(f"--- {cam} ---")
        print(top[["ts","file","rel_s","rms","peak"]].to_string(index=False))
