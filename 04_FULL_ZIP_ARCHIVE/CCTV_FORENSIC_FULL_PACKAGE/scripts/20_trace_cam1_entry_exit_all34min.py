import os, av, cv2, numpy as np, pandas as pd
from PIL import Image, ImageDraw

PROJ = "/home/antigravity/CCTV_FORENSIC_PROJECT"
ORIG = os.path.join(PROJ, "originals")
OUT = os.path.join(PROJ, "cross_camera_analysis", "cam1_entry_exit")
os.makedirs(OUT, exist_ok=True)

# 1. Check cam1 across ALL 34 minutes (01:40 - 02:14) specifically on the EXACT zone where the flashlight/person appeared!
#    Zone A (alcove_gap): x=1380..1540, y=320..520 (behind the brick pillar — the storage room entrance / side yard!)
#    Zone B (left_tree_gap): x=0..300, y=300..650 (far left alley!)
#    Zone C (blue_light_check): bright bluish/white localized spot (max - median > 60) inside Zone A!
files = sorted(f for f in os.listdir(ORIG) if f.startswith("cam1_") and f.endswith(".dav"))

# Baseline reference from cam1_01-40_01-45.dav f00000 (early quiet moment)
c0 = av.open(os.path.join(ORIG, files[0]))
s0 = c0.streams.video[0]
ref_im = next(c0.decode(s0)).to_ndarray(format="bgr24")
c0.close()
ref_g = cv2.cvtColor(ref_im, cv2.COLOR_BGR2GRAY).astype(np.float32)

rows = []
for fn in files:
    seg = fn.split("_")[1]
    hh, mm = map(int, seg.split("-"))
    c = av.open(os.path.join(ORIG, fn))
    s = c.streams.video[0]
    s.codec_context.skip_frame = "NONKEY"
    for kf, fr in enumerate(c.decode(s)):
        im = fr.to_ndarray(format="bgr24")
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
        t_tot = hh*3600 + mm*60 + kf*2
        th, rem = divmod(t_tot, 3600); tm, ts = divmod(rem, 60)
        ts_s = f"{th:02d}:{tm:02d}:{ts:02d}"
        
        # Zone A: gap behind left brick corner of gate alcove (where flashlight & leg appeared at 01:47:20!)
        za = g[320:520, 1380:1540]
        za_ref = ref_g[320:520, 1380:1540]
        # Fog-invariant peak-over-local-median (catches flashlight LED beam instantly!)
        za_flash = float(np.max(za - np.median(za)) - np.max(za_ref - np.median(za_ref)))
        za_p99 = float(np.percentile(za - np.median(za), 99.5))
        za_diff = float(np.abs((za - np.median(za)) - (za_ref - np.median(za_ref))).mean())
        
        # Zone D: check walkway foreground right in front of camera
        zw = g[450:950, 1100:1900]
        zw_ref = ref_g[450:950, 1100:1900]
        zw_diff = float(np.abs((zw - np.median(zw)) - (zw_ref - np.median(zw_ref))).mean())
        
        rows.append({
            "file": fn, "kf": kf, "ts": ts_s,
            "za_flash_spike": round(za_flash, 1),
            "za_p995_rel": round(za_p99, 1),
            "za_struct_diff": round(za_diff, 2),
            "walkway_diff": round(zw_diff, 2),
        })
    c.close()

df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, "cam1_zoneA_flashlight_person_scan.csv"), index=False)

print("=== TOP 30 FLASHLIGHT / PERSON SPIKES IN CAM1 ALCOVE GAP (01:40–02:14Z) ===")
hits = df[df["za_p995_rel"] > 65].sort_values("za_p995_rel", ascending=False)
print(f"Total frames with bright localized light in alcove gap (p99.5_rel > 65): {len(hits)}")
print(hits.head(35).to_string(index=False))

print("\n=== CHRONOLOGICAL SUMMARY OF CAM1 ALCOVE GAP FLASHLIGHT ACTIVITY ===")
hits_c = df[df["za_p995_rel"] > 60].sort_values("ts")
if len(hits_c) > 0:
    print(f"First appearance: {hits_c['ts'].iloc[0]} | Last appearance: {hits_c['ts'].iloc[-1]}")
    # Print minute-by-minute count
    hits_c = hits_c.copy()
    hits_c["minute"] = hits_c["ts"].str[:5]
    print(hits_c.groupby("minute").agg(count=("kf","count"), max_p995=("za_p995_rel","max"), max_diff=("za_struct_diff","max")).to_string())

print("\n=== TOP 20 CAM1 STRUCTURAL DIFF IN ALCOVE GAP (za_struct_diff) ===")
print(df.sort_values("za_struct_diff", ascending=False).head(20).to_string(index=False))

# Extract top 16 distinct alcove-gap zoom frames across the ENTIRE timeline!
sel = []
for _, r in df.sort_values("za_p995_rel", ascending=False).iterrows():
    t_s = int(r["ts"][:2])*3600 + int(r["ts"][3:5])*60 + int(r["ts"][6:8])
    if all(abs(t_s - s["t_s"]) >= 12 for s in sel):
        sel.append({**r.to_dict(), "t_s": t_s})
    if len(sel) >= 16: break
sel.sort(key=lambda x: x["t_s"])

by_f = {}
for x in sel: by_f.setdefault(x["file"], []).append(x)
thumbs = []
for fn, xs in sorted(by_f.items()):
    want = {int(x["kf"]): x for x in xs}
    c = av.open(os.path.join(ORIG, fn))
    s = c.streams.video[0]
    s.codec_context.skip_frame = "NONKEY"
    for kf, fr in enumerate(c.decode(s)):
        if kf in want:
            x = want[kf]
            im = fr.to_ndarray(format="bgr24")
            crop = im[280:600, 1280:1620]
            cv2.imwrite(os.path.join(OUT, f"cam1_gap_{x['ts'].replace(':','-')}_kf{kf}.png"), crop)
            thumbs.append((f"{x['ts']} p={x['za_p995_rel']:.0f} d={x['za_struct_diff']:.1f}", cv2.cvtColor(cv2.resize(crop, (340,320)), cv2.COLOR_BGR2RGB)))
    c.close()
thumbs.sort(key=lambda x: x[0])
sh = Image.new("RGB", (4*340, 4*340), (10,10,10))
dr = ImageDraw.Draw(sh)
for i, (lb, arr) in enumerate(thumbs[:16]):
    r, col = divmod(i, 4)
    sh.paste(Image.fromarray(arr), (col*340, r*340))
    dr.text((col*340+6, r*340+322), lb, fill=(240,240,240))
sh.save(os.path.join(OUT, "cam1_alcove_gap_timeline_top16.png"))
print("Saved cam1_alcove_gap_timeline_top16.png!")
