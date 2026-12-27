import os, glob, av, cv2, numpy as np
import pandas as pd
from PIL import Image, ImageDraw

PROJ = "/home/antigravity/CCTV_FORENSIC_PROJECT"
ORIG = os.path.join(PROJ, "originals")
OUT = os.path.join(PROJ, "cross_camera_analysis", "cam7_people_trace")
os.makedirs(OUT, exist_ok=True)

def enhance_ir(bgr):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    p2, p98 = np.percentile(g, (1.5, 98.5))
    ge = np.clip((g - p2) * 255.0 / max(p98 - p2, 1.0), 0, 255).astype(np.uint8)
    cl = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8,8)).apply(ge)
    return cl

def save_sheet(tiles, outp, cols=6, tw=360):
    if not tiles: return
    th = int(tw * tiles[0][1].shape[0] / tiles[0][1].shape[1])
    rows = (len(tiles) + cols - 1) // cols
    sh = Image.new("RGB", (cols*tw, rows*(th+20)), (10,10,10))
    dr = ImageDraw.Draw(sh)
    for i, (lbl, arr) in enumerate(tiles):
        r, col = divmod(i, cols)
        p = Image.fromarray(arr).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
        sh.paste(p, (col*tw, r*(th+20)))
        dr.text((col*tw+4, r*(th+20)+th+3), lbl, fill=(255,240,180))
    sh.save(outp)
    print(f"Saved {os.path.basename(outp)} ({len(tiles)} tiles)", flush=True)

# 1. CAM7 01:48:36 - 01:48:45 at 5 fps (every 5 frames) -> FULL 2-person movement check!
print("=== 1. CAM7 01:48:36-45 (5 fps zoom + save 25 fps raw PNGs) ===", flush=True)
d_w1 = os.path.join(PROJ, "extracted_frames", "additional_cameras", "cam7_01-48-36_45_25fps")
os.makedirs(d_w1, exist_ok=True)
c = av.open(os.path.join(ORIG, "cam7_01-45_01-50.dav"))
s = c.streams.video[0]
t_z = []
for fi, fr in enumerate(c.decode(s)):
    if fi > int(225*25): break
    if int(216*25) <= fi <= int(225*25):  # 01:48:36 to 01:48:45
        im = fr.to_ndarray(format="bgr24")
        if fi in range(217*25, 222*25):  # save full 25 fps during peak visibility
            cv2.imwrite(os.path.join(d_w1, f"cam7_f{fi:05d}.png"), im)
        if (fi - 216*25) % 5 == 0:
            cl = enhance_ir(im)
            sec = fi / 25.0
            mm, ss = divmod(sec, 60)
            t_z.append((f"f{fi:05d} 01:{45+int(mm):02d}:{ss:05.2f}", cl[520:1080, 480:1120]))
c.close()
save_sheet(t_z, os.path.join(OUT, "cam7_01-48-36_to_45_5fps_2person_zoom.png"), cols=6, tw=320)

# 2. CAM7 01:49:18 - 01:50:00 (1 fps zoom, save full frames for key moments)
print("=== 2. CAM7 01:49:18-01:50:00 (1 fps zoom) ===", flush=True)
d_w2 = os.path.join(PROJ, "extracted_frames", "additional_cameras", "cam7_01-49-18_01-50-00")
os.makedirs(d_w2, exist_ok=True)
c = av.open(os.path.join(ORIG, "cam7_01-45_01-50.dav"))
s = c.streams.video[0]
t_z2 = []
for fi, fr in enumerate(c.decode(s)):
    if fi > 7499: break
    if int(258*25) <= fi <= 7499 and (fi - 258*25) % 25 == 0:
        im = fr.to_ndarray(format="bgr24")
        cl = enhance_ir(im)
        sec = fi / 25.0
        mm, ss = divmod(sec, 60)
        t_z2.append((f"f{fi:05d} 01:{45+int(mm):02d}:{ss:05.2f}", cl[520:1080, 480:1120]))
        if 260*25 <= fi <= 298*25:
            cv2.imwrite(os.path.join(d_w2, f"cam7_f{fi:05d}.png"), im)
c.close()
save_sheet(t_z2, os.path.join(OUT, "cam7_01-49-18_to_01-50-00_1fps_zoom.png"), cols=6, tw=320)

# 3. CAM7 02:09:50 - 02:11:10 (exit/return! 02:10:02 & 02:10:48!)
print("=== 3. CAM7 02:09:50-02:11:10 (2 fps check) ===", flush=True)
d_w3 = os.path.join(PROJ, "extracted_frames", "additional_cameras", "cam7_02-09-50_02-11-10")
os.makedirs(d_w3, exist_ok=True)
t_z3 = []
for fn, base_s, f0, f1 in [
    ("cam7_02-05_02-10.dav", 2*3600+5*60, 290*25, 300*25),
    ("cam7_02-10_02-14.dav", 2*3600+10*60, 0, 70*25),
]:
    c = av.open(os.path.join(ORIG, fn))
    s = c.streams.video[0]
    for fi, fr in enumerate(c.decode(s)):
        if fi > f1: break
        if fi >= f0 and (fi - f0) % 25 == 0:
            im = fr.to_ndarray(format="bgr24")
            cl = enhance_ir(im)
            tot = base_s + fi / 25.0
            h, rem = divmod(tot, 3600); m, ss = divmod(rem, 60)
            t_z3.append((f"{fn[5:10]} f{fi:05d} {int(h):02d}:{int(m):02d}:{ss:05.2f}", cl[520:1080, 480:1150]))
            if (fn == "cam7_02-10_02-14.dav" and (fi <= 15*25 or 40*25 <= fi <= 58*25)):
                cv2.imwrite(os.path.join(d_w3, f"{fn[5:10]}_f{fi:05d}.png"), im)
    c.close()
save_sheet(t_z3, os.path.join(OUT, "cam7_02-09-50_to_02-11-10_1fps_exit_zoom.png"), cols=6, tw=320)

# 4. Also check CAM7 FULL 01:40-02:14 YARD (with concrete roof edge PROPERLY masked x>=350, y>=215!)
#    Specifically look for ALL appearances of people in the clear yard/walkway!
print("=== 4. CAM7 01:40-02:14 clean yard-only person scan ===", flush=True)
files = sorted(glob.glob(os.path.join(ORIG, "cam7_*.dav")))
frames = []
metas = []
for fp in files:
    fn = os.path.basename(fp)
    hh, mm = fn.split("_")[1].split("-")
    base_s = int(hh)*3600 + int(mm)*60
    c = av.open(fp)
    s = c.streams.video[0]
    s.codec_context.skip_frame = "NONKEY"
    for kf, fr in enumerate(c.decode(s)):
        arr = fr.to_ndarray(format="bgr24")
        g = cv2.cvtColor(cv2.resize(arr, (640, 360)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        hp = g - cv2.GaussianBlur(g, (0, 0), sigmaX=7.0)
        frames.append((hp.astype(np.float16), g.astype(np.uint8)))
        metas.append((base_s + kf*2.0, fn, kf))
    c.close()

mask = np.ones((360, 640), dtype=np.uint8)
mask[0:48, :] = 0
mask[0:250, 0:65] = 0
mask[325:360, 0:155] = 0
mask[210:360, 345:640] = 0  # fully exclude concrete rooftop edge!
# Exclude bright wall lamps top-right
cv2.fillPoly(mask, [np.array([[370,40],[560,90],[560,185],[360,120]], np.int32)], 0)

rows = []
n = len(frames)
for i in range(n):
    lo, hi = max(0, i-6), min(n, i+7)
    nbrs = [j for j in range(lo, hi) if abs(j-i) >= 2]
    bg = np.median(np.stack([frames[j][0].astype(np.float32) for j in nbrs], axis=0), axis=0)
    d = np.abs(frames[i][0].astype(np.float32) - bg) * mask
    _, bw = cv2.threshold(d, 7.0, 255, cv2.THRESH_BINARY)
    bw = cv2.morphologyEx(bw.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((5,5), np.uint8))
    nc, lb, st, _ = cv2.connectedComponentsWithStats(bw)
    best_sc, best_box, best_ar = 0.0, (0,0,0,0), 0
    for cid in range(1, nc):
        ar = int(st[cid, cv2.CC_STAT_AREA])
        w, h = int(st[cid, 2]), int(st[cid, 3])
        if 35 <= ar <= 3500 and w < 140:
            x, y = int(st[cid, 0]), int(st[cid, 1])
            sc = float(d[y:y+h, x:x+w][lb[y:y+h, x:x+w]==cid].mean() * np.sqrt(ar))
            if sc > best_sc:
                best_sc, best_box, best_ar = sc, (x, y, x+w, y+h), ar
    sec, fn, kf = metas[i]
    hh, rem = divmod(int(sec), 3600); mm, ss = divmod(rem, 60)
    rows.append({"idx": i, "ts": f"{hh:02d}:{mm:02d}:{ss:02d}", "abs_s": sec, "file": fn, "kf": kf,
                 "score": best_sc, "area": best_ar, "x1": best_box[0], "y1": best_box[1], "x2": best_box[2], "y2": best_box[3]})

df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, "cam7_clean_yard_scan.csv"), index=False)
chosen = []
for _, r in df.sort_values("score", ascending=False).iterrows():
    if all(abs(r["abs_s"] - c["abs_s"]) >= 8 for c in chosen):
        chosen.append(r)
        if len(chosen) >= 24: break
chosen.sort(key=lambda x: x["abs_s"])

tiles = []
for r in chosen:
    g = frames[int(r["idx"])][1]
    p2, p98 = np.percentile(g, (2, 98))
    ge = np.clip((g - p2) * 255.0 / max(p98 - p2, 1.0), 0, 255).astype(np.uint8)
    vis = cv2.cvtColor(cv2.createCLAHE(2.2, (8,8)).apply(ge), cv2.COLOR_GRAY2BGR)
    cv2.rectangle(vis, (int(r["x1"]), int(r["y1"])), (int(r["x2"]), int(r["y2"])), (0,255,255), 2)
    tiles.append((f"{r['ts']} sc={r['score']:.0f} a={int(r['area'])}", cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)))
save_sheet(tiles, os.path.join(OUT, "cam7_clean_yard_top24_chronological.png"), cols=6, tw=360)
for r in chosen:
    print(f"  {r['ts']} sc={r['score']:6.1f} a={int(r['area']):4d} box=({int(r['x1'])},{int(r['y1'])}-{int(r['x2'])},{int(r['y2'])})")
print("DONE!", flush=True)
