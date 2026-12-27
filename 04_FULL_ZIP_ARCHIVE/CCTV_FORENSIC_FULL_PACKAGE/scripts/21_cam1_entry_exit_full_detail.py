import os, av, cv2, numpy as np
from PIL import Image, ImageDraw

PROJ = "/home/antigravity/CCTV_FORENSIC_PROJECT"
ORIG = os.path.join(PROJ, "originals")
OUT = os.path.join(PROJ, "cross_camera_analysis", "cam1_entry_exit")
os.makedirs(OUT, exist_ok=True)

# 1. Decode cam1_01-45_01-50.dav kf=40..149 (01:46:20 to 01:49:58) at 2s step
#    Compute FRAME-TO-FRAME difference inside the alcove gap (x=1340..1560, y=300..560)
#    AND in the open driveway (x=1500..1920, y=350..850) so fog doesn't mask a person walking!
def scan_gap_seq(fn, base_m, k_start=0, k_end=150):
    c = av.open(os.path.join(ORIG, fn))
    s = c.streams.video[0]
    s.codec_context.skip_frame = "NONKEY"
    prev = None
    prev_full = None
    hits = []
    crops = []
    for kf, fr in enumerate(c.decode(s)):
        if kf < k_start: continue
        if kf > k_end: break
        im = fr.to_ndarray(format="bgr24")
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
        crop = im[320:560, 1300:1560]
        gc = g[320:560, 1300:1560]
        if prev is not None:
            # Subtract local median delta to ignore fog
            dc = (gc - np.median(gc)) - (prev - np.median(prev))
            d_mean = float(np.abs(dc).mean())
            d_max = float(np.max(np.abs(dc)))
            d_frac = float((np.abs(dc) > 25).mean())
            # Also check blue/white flashlight: B - R or high intensity spike
            if d_frac > 0.012 or d_max > 90:
                mm, ss = divmod(kf*2, 60)
                ts_s = f"01:{base_m+mm:02d}:{ss:02d}"
                hits.append((d_frac, d_max, ts_s, kf))
                crops.append((ts_s, kf, d_frac, crop.copy(), im.copy()))
        prev = gc
    c.close()
    return hits, crops

print("=== Scanning cam1 01:45-02:00 (gap motion relative to previous I-frame) ===")
all_crops = []
for fn, bm in [("cam1_01-45_01-50.dav", 45), ("cam1_01-50_01-55.dav", 50), ("cam1_01-55_02-00.dav", 55), ("cam1_02-00_02-05.dav", 60)]:
    hits, crops = scan_gap_seq(fn, bm)
    print(f"  {fn}: {len(hits)} active gap events")
    for df, dm, ts_s, kf in hits[:15]:
        # Adjust hour if bm==60
        print(f"    {ts_s} (kf{kf}): frac={df:.4f} max={dm:.1f}")
    all_crops.extend(crops)

# Build visual contact sheet of top 36 gap-motion events across 01:45–02:05 (prioritize 01:46:40–01:49:30!)
def hr_fix(ts_s):
    parts = ts_s.split(":")
    h, m, s = int(parts[0]), int(parts[1]), int(parts[2])
    while m >= 60:
        m -= 60; h += 1
    return f"{h:02d}:{m:02d}:{s:02d}"

# Save sorted sheet of ALL detected events in 01:45-01:55 + top from 01:55-02:05
w_crops = [(hr_fix(t), kf, df, c, im) for t, kf, df, c, im in all_crops]
# Dedupe/sort by time, prioritize active window
sel = [x for x in w_crops if "01:46:00" <= x[0] <= "01:51:30"]
if len(sel) < 36:
    extra = sorted([x for x in w_crops if x[0] > "01:51:30"], key=lambda z: -z[2])[:36-len(sel)]
    sel.extend(extra)
sel.sort(key=lambda x: x[0])

cols = 6
rows = (len(sel) + cols - 1) // cols
sh = Image.new("RGB", (cols*260, rows*260), (10,10,10))
dr = ImageDraw.Draw(sh)
for i, (ts_s, kf, df, c, im) in enumerate(sel[:42]):
    r, col = divmod(i, cols)
    sh.paste(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)), (col*260, r*260))
    dr.text((col*260+4, r*260+242), f"{ts_s} kf{kf} f={df:.3f}", fill=(255,240,180))
    # Save best high-activity full frames
    if df > 0.03:
        cv2.imwrite(os.path.join(OUT, f"cam1_event_{ts_s.replace(':','-')}_kf{kf}.png"), im)
sh.save(os.path.join(OUT, "cam1_01-46_to_02-05_moving_people_sheet.png"))
print(f"Saved cam1_01-46_to_02-05_moving_people_sheet.png ({len(sel[:42])} tiles)")

# 2. Extract FULL 25 FPS sequence around cam1_01-45_01-50.dav kf=70 (01:47:20 -> f03500)
#    Frames f03350..f03650 (01:47:14 to 01:47:26, step=6 -> 4 fps = 50 tiles!)
c = av.open(os.path.join(ORIG, "cam1_01-45_01-50.dav"))
s = c.streams.video[0]
thumbs = []
out_d = os.path.join(PROJ, "extracted_frames", "camera_01", "cam1_entry_01-47")
os.makedirs(out_d, exist_ok=True)
for fi, fr in enumerate(c.decode(s)):
    if fi > 3700: break
    if 3350 <= fi <= 3700 and (fi - 3350) % 5 == 0:
        im = fr.to_ndarray(format="bgr24")
        crop = im[300:580, 1280:1580]
        cv2.imwrite(os.path.join(out_d, f"cam1_f{fi:05d}.png"), im)
        thumbs.append((fi, cv2.cvtColor(cv2.resize(crop, (300,280)), cv2.COLOR_BGR2RGB)))
c.close()

c2 = 6
r2 = (len(thumbs) + c2 - 1) // c2
sh2 = Image.new("RGB", (c2*300, r2*298), (10,10,10))
dr2 = ImageDraw.Draw(sh2)
for i, (fi, arr) in enumerate(thumbs):
    r, col = divmod(i, c2)
    sh2.paste(Image.fromarray(arr), (col*300, r*298))
    sec = fi / 25.0
    mm, ss = divmod(sec, 60)
    dr2.text((col*300+4, r*298+282), f"f{fi:05d} 01:{45+int(mm):02d}:{ss:05.2f}", fill=(240,240,240))
sh2.save(os.path.join(OUT, "cam1_01-47-14_to_01-47-28_5fps_zoom.png"))
print(f"Saved cam1_01-47-14_to_01-47-28_5fps_zoom.png ({len(thumbs)} tiles)")
