import os, glob, av, cv2, numpy as np
import pandas as pd
from PIL import Image, ImageDraw

PROJ = "/home/antigravity/CCTV_FORENSIC_PROJECT"
ORIG = os.path.join(PROJ, "originals")
OUT = os.path.join(PROJ, "cross_camera_analysis", "cam7_people_trace")
os.makedirs(OUT, exist_ok=True)

# 1. Extract CAM7 01:48:10 to 01:49:10 at 1 fps (full frame + zoom bottom half!)
c = av.open(os.path.join(ORIG, "cam7_01-45_01-50.dav"))
s = c.streams.video[0]
tiles_full, tiles_zoom = [], []
for fi, fr in enumerate(c.decode(s)):
    if fi > int(250*25): break  # 01:49:10
    if int(190*25) <= fi <= int(250*25) and (fi - int(190*25)) % 25 == 0:
        im = fr.to_ndarray(format="bgr24")
        t_s = fi / 25.0
        mm, ss = divmod(t_s, 60)
        lbl = f"f{fi:05d} 01:{45+int(mm):02d}:{ss:05.2f}"
        # Enhance visibility of person in fog
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        p2, p98 = np.percentile(g, (2, 98))
        ge = np.clip((g - p2) * 255.0 / max(p98 - p2, 1.0), 0, 255).astype(np.uint8)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8,8)).apply(ge)
        tiles_full.append((lbl, clahe))
        tiles_zoom.append((lbl, clahe[620:1080, 350:1150]))
        if 210*25 <= fi <= 228*25:
            cv2.imwrite(os.path.join(OUT, f"cam7_01-48_f{fi:05d}.png"), im)
c.close()

def save_sheet(tiles, outp, cols=6, tw=320):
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
    print(f"Saved {os.path.basename(outp)} ({len(tiles)} tiles)")

save_sheet(tiles_full, os.path.join(OUT, "cam7_01-48-10_to_01-49-10_1fps_full.png"), cols=6, tw=360)
save_sheet(tiles_zoom, os.path.join(OUT, "cam7_01-48-10_to_01-49-10_1fps_zoom.png"), cols=6, tw=360)

# 2. Scan ALL 34 min of CAM7 specifically in the YARD / COURTYARD / LIT DOORWAY zone
#    Masking out the bright IR leaf (x<180), top-right wall lamps, and static concrete roof edge!
files = sorted(glob.glob(os.path.join(ORIG, "cam7_*.dav")))
frames = []
meta = []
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
        hp = g - cv2.GaussianBlur(g, (0, 0), sigmaX=7.0)  # tighter high-pass for small human silhouettes
        frames.append((hp.astype(np.float16), g.astype(np.uint8)))
        meta.append((base_s + kf*2.0, fn, kf))
    c.close()

# Ground/yard mask (exclude left leaf, wall lamps, concrete roof corners, OSD)
mask = np.ones((360, 640), dtype=np.uint8)
mask[0:45, :] = 0
mask[0:240, 0:65] = 0       # left leaf
mask[325:360, 0:155] = 0    # OSD
mask[220:360, 385:640] = 0  # concrete rooftop foreground
# Wall lamps top-right polygon
poly = np.array([[370,40],[550,90],[550,180],[360,115]], np.int32)
cv2.fillPoly(mask, [poly], 0)
# Wait keep doorway right below the wall lamps! Check doorway polygon separately later!

# Compare each frame to local temporal median of neighbors (k-6..k-2, k+2..k+6 -> removes slow fog drift & keeps moving people!)
n = len(frames)
rows = []
for i in range(n):
    lo = max(0, i-6); hi = min(n, i+7)
    nbrs = [j for j in range(lo, hi) if abs(j - i) >= 2]
    if not nbrs: continue
    bg = np.median(np.stack([frames[j][0].astype(np.float32) for j in nbrs], axis=0), axis=0)
    hp = frames[i][0].astype(np.float32)
    d = np.abs(hp - bg) * mask
    # Look specifically for human-sized bright/dark blobs (threshold 6.0 on tight high-pass!)
    _, bw = cv2.threshold(d, 6.0, 255, cv2.THRESH_BINARY)
    bw = cv2.morphologyEx(bw.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((5,5), np.uint8))
    nc, lb, st, _ = cv2.connectedComponentsWithStats(bw)
    best_sc, best_box, best_ar = 0.0, (0,0,0,0), 0
    for cid in range(1, nc):
        ar = int(st[cid, cv2.CC_STAT_AREA])
        w, h = int(st[cid, 2]), int(st[cid, 3])
        if 30 <= ar <= 4000 and w < 180:  # reject giant rain/fog streaks
            x, y = int(st[cid, 0]), int(st[cid, 1])
            sub = d[y:y+h, x:x+w]
            m_c = (lb[y:y+h, x:x+w] == cid)
            # Favor vertical-ish compact blobs (people!)
            aspect = h / max(w, 1)
            sc = float(sub[m_c].mean() * np.sqrt(ar) * (1.2 if aspect >= 1.1 else 0.9))
            if sc > best_sc:
                best_sc, best_box, best_ar = sc, (x, y, x+w, y+h), ar
    sec, fn, kf = meta[i]
    hh, rem = divmod(int(sec), 3600); mm, ss = divmod(rem, 60)
    rows.append({"idx": i, "ts": f"{hh:02d}:{mm:02d}:{ss:02d}", "abs_s": sec, "file": fn, "kf": kf,
                 "score": best_sc, "area": best_ar, "x1": best_box[0], "y1": best_box[1], "x2": best_box[2], "y2": best_box[3]})

df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, "cam7_yard_person_scan.csv"), index=False)

# Pick top 24 separated peaks (min 10s apart)
chosen = []
for _, r in df.sort_values("score", ascending=False).iterrows():
    if all(abs(r["abs_s"] - c["abs_s"]) >= 10 for c in chosen):
        chosen.append(r)
        if len(chosen) >= 24: break
chosen.sort(key=lambda x: x["abs_s"])

cols, tw, th = 6, 360, 202
rows_n = (len(chosen) + cols - 1) // cols
sh = Image.new("RGB", (cols*tw, rows_n*(th+22)), (12,12,12))
dr = ImageDraw.Draw(sh)
for j, r in enumerate(chosen):
    g = frames[int(r["idx"])][1]
    p2, p98 = np.percentile(g, (2, 98))
    ge = np.clip((g - p2) * 255.0 / max(p98 - p2, 1.0), 0, 255).astype(np.uint8)
    vis = cv2.cvtColor(cv2.createCLAHE(2.5, (8,8)).apply(ge), cv2.COLOR_GRAY2BGR)
    cv2.rectangle(vis, (int(r["x1"]), int(r["y1"])), (int(r["x2"]), int(r["y2"])), (0,255,255), 2)
    vis_r = cv2.resize(vis, (tw, th))
    rr, cc = divmod(j, cols)
    sh.paste(Image.fromarray(cv2.cvtColor(vis_r, cv2.COLOR_BGR2RGB)), (cc*tw, rr*(th+22)))
    dr.text((cc*tw+4, rr*(th+22)+th+4), f"{r['ts']} sc={r['score']:.0f} a={int(r['area'])}", fill=(255,240,170))
sh.save(os.path.join(OUT, "cam7_top24_yard_people_chronological.png"))
print("Saved cam7_top24_yard_people_chronological.png!")
for r in chosen:
    print(f"  {r['ts']} ({r['file']} kf{int(r['kf'])}) sc={r['score']:6.1f} a={int(r['area']):4d} box=({int(r['x1'])},{int(r['y1'])}-{int(r['x2'])},{int(r['y2'])})")
