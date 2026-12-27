import os, glob, av, cv2, numpy as np
import pandas as pd
from PIL import Image, ImageDraw

PROJ = "/home/antigravity/CCTV_FORENSIC_PROJECT"
ORIG = os.path.join(PROJ, "originals")
OUT = os.path.join(PROJ, "cross_camera_analysis", "ultra_sensitive_entry_exit")
os.makedirs(OUT, exist_ok=True)

def fmt_ts(sec):
    sec = int(round(sec))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"

def file_start_sec(fn):
    hh, mm = fn.split("_")[1].split("-")
    return int(hh)*3600 + int(mm)*60

# 1. CAM1 full 34-min alcove corner timeline (every 30s -> 68 tiles!)
print("=== 1. Building CAM1 34-min alcove & white-door timeline ===", flush=True)
cam1_files = sorted(glob.glob(os.path.join(ORIG, "cam1_*.dav")))
tiles_gap = []
tiles_all = []
for fp in cam1_files:
    fn = os.path.basename(fp)
    base_s = file_start_sec(fn)
    c = av.open(fp)
    s = c.streams.video[0]
    s.codec_context.skip_frame = "NONKEY"
    for kf, fr in enumerate(c.decode(s)):
        if kf % 15 == 0:  # every 30 seconds
            im = fr.to_ndarray(format="bgr24")
            ts_s = fmt_ts(base_s + kf*2)
            # Crop 1: alcove left brick pillar corner (where person stands!)
            crop = im[290:570, 1280:1600]
            tiles_gap.append((ts_s, cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
            # Crop 2: right white door + shoes + recessed gate
            crop2 = im[240:600, 1450:1920]
            tiles_all.append((ts_s, cv2.cvtColor(crop2, cv2.COLOR_BGR2RGB)))
    c.close()

def save_grid(tiles, outp, cols=10, tw=240):
    th = int(tw * tiles[0][1].shape[0] / tiles[0][1].shape[1])
    rows = (len(tiles) + cols - 1) // cols
    sh = Image.new("RGB", (cols*tw, rows*(th+18)), (10,10,10))
    dr = ImageDraw.Draw(sh)
    for i, (lbl, arr) in enumerate(tiles):
        r, col = divmod(i, cols)
        p = Image.fromarray(arr).resize((tw, th), Image.Resampling.LANCZOS)
        sh.paste(p, (col*tw, r*(th+18)))
        dr.text((col*tw+4, r*(th+18)+th+2), lbl, fill=(255,240,170))
    sh.save(outp)
    print(f"Saved {os.path.basename(outp)} ({len(tiles)} tiles)", flush=True)

save_grid(tiles_gap, os.path.join(OUT, "cam1_alcove_full_34min_every30s.png"), cols=10, tw=220)
save_grid(tiles_all, os.path.join(OUT, "cam1_gate_door_full_34min_every30s.png"), cols=10, tw=240)

# 2. Ultra-sensitive scan of CAM6, CAM5, CAM2 (threshold=4.5, glare bulbs masked!)
def make_mask(cam):
    m = np.ones((360, 640), dtype=np.uint8)
    m[0:28, 490:640] = 0
    m[325:360, 0:155] = 0
    if cam == "cam6":
        # Mask bright floodlight above gate
        cv2.rectangle(m, (320, 0), (470, 95), 0, -1)
    elif cam == "cam5":
        # Mask left lamp & right lamp glare
        cv2.circle(m, (20, 40), 70, 0, -1)
        cv2.circle(m, (550, 65), 60, 0, -1)
    elif cam == "cam2":
        # Mask huge glare bulb right edge & tree vines left edge slightly
        cv2.circle(m, (615, 95), 95, 0, -1)
    return m

for cam in ["cam6", "cam5", "cam2"]:
    print(f"\n=== 2. Ultra-sensitive scan of {cam} ===", flush=True)
    files = sorted(glob.glob(os.path.join(ORIG, f"{cam}_*.dav")))
    hps, grays, metas = [], [], []
    for fp in files:
        fn = os.path.basename(fp)
        base_s = file_start_sec(fn)
        c = av.open(fp)
        s = c.streams.video[0]
        s.codec_context.skip_frame = "NONKEY"
        for kf, fr in enumerate(c.decode(s)):
            arr = fr.to_ndarray(format="bgr24")
            sm = cv2.resize(arr, (640, 360), interpolation=cv2.INTER_AREA)
            g = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY).astype(np.float32)
            # Also equalize global brightness delta before HP
            hp = g - cv2.GaussianBlur(g, (0, 0), sigmaX=8.0)
            hps.append(hp.astype(np.float16))
            grays.append(sm)
            metas.append((base_s + kf*2.0, fn, kf))
        c.close()

    mask = make_mask(cam).astype(np.float32)
    n = len(hps)
    rows = []
    # Local temporal median of neighbors +-12s (excluding immediate +-2s)
    for i in range(n):
        lo, hi = max(0, i-6), min(n, i+7)
        nbrs = [j for j in range(lo, hi) if abs(j-i) >= 2]
        bg = np.median(np.stack([hps[j].astype(np.float32) for j in nbrs], axis=0), axis=0)
        d = np.abs(hps[i].astype(np.float32) - bg) * mask
        # Low threshold = 4.5 (catches dark shadows / distant silhouettes!)
        _, bw = cv2.threshold(d, 4.5, 255, cv2.THRESH_BINARY)
        bw = cv2.morphologyEx(bw.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
        bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((5,5), np.uint8))
        nc, lb, st, _ = cv2.connectedComponentsWithStats(bw)
        best_sc, best_box, best_ar = 0.0, (0,0,0,0), 0
        for cid in range(1, nc):
            ar = int(st[cid, cv2.CC_STAT_AREA])
            w, h = int(st[cid, 2]), int(st[cid, 3])
            if 25 <= ar <= 8000:
                x, y = int(st[cid, 0]), int(st[cid, 1])
                sub = d[y:y+h, x:x+w]
                sc = float(sub[lb[y:y+h, x:x+w] == cid].mean() * np.sqrt(ar))
                if sc > best_sc:
                    best_sc, best_box, best_ar = sc, (x, y, x+w, y+h), ar
        sec, fn, kf = metas[i]
        rows.append({"idx": i, "ts": fmt_ts(sec), "abs_s": sec, "file": fn, "kf": kf,
                     "score": best_sc, "area": best_ar,
                     "x1": best_box[0], "y1": best_box[1], "x2": best_box[2], "y2": best_box[3]})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, f"{cam}_ultrasensitive.csv"), index=False)
    chosen = []
    for _, r in df.sort_values("score", ascending=False).iterrows():
        if all(abs(r["abs_s"] - c["abs_s"]) >= 12 for c in chosen):
            chosen.append(r)
            if len(chosen) >= 16: break
    # Save visual sheet with CLAHE brightness boost
    cols, tw, th = 4, 480, 270
    rows_n = (len(chosen) + cols - 1) // cols
    sh = Image.new("RGB", (cols*tw, rows_n*(th+22)), (12,12,12))
    dr = ImageDraw.Draw(sh)
    for j, r in enumerate(chosen):
        vis = grays[int(r["idx"])].copy()
        lab = cv2.cvtColor(vis, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.createCLAHE(2.5, (8,8)).apply(l)
        vis = cv2.cvtColor(cv2.merge([l,a,b]), cv2.COLOR_LAB2BGR)
        cv2.rectangle(vis, (int(r["x1"]), int(r["y1"])), (int(r["x2"]), int(r["y2"])), (0,255,255), 2)
        rr, cc = divmod(j, cols)
        sh.paste(Image.fromarray(cv2.cvtColor(cv2.resize(vis, (tw, th)), cv2.COLOR_BGR2RGB)), (cc*tw, rr*(th+22)))
        dr.text((cc*tw+4, rr*(th+22)+th+4), f"{cam.upper()} {r['ts']} sc={r['score']:.0f} a={int(r['area'])}", fill=(255,240,170))
    sh.save(os.path.join(OUT, f"{cam}_top16_ultrasensitive.png"))
    print(f"  {cam} top score={df['score'].max():.1f} @ {df.loc[df['score'].idxmax(),'ts']}", flush=True)
    for r in chosen[:6]:
        print(f"    {r['ts']} sc={r['score']:6.1f} a={int(r['area']):4d} box=({int(r['x1'])},{int(r['y1'])}-{int(r['x2'])},{int(r['y2'])})", flush=True)
    del hps, grays

print("\nALL DONE!", flush=True)
