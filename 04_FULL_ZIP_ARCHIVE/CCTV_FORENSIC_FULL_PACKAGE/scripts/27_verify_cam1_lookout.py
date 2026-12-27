import os, av, cv2, numpy as np
from PIL import Image, ImageDraw

PROJ = "/home/antigravity/CCTV_FORENSIC_PROJECT"
ORIG = os.path.join(PROJ, "originals")
OUT = os.path.join(PROJ, "cross_camera_analysis", "cam1_entry_exit")

def save_grid(tiles, outp, cols=6, tw=240):
    th = int(tw * tiles[0][1].shape[0] / tiles[0][1].shape[1])
    rows = (len(tiles) + cols - 1) // cols
    sh = Image.new("RGB", (cols*tw, rows*(th+18)), (10,10,10))
    dr = ImageDraw.Draw(sh)
    for i, (lbl, arr) in enumerate(tiles):
        r, col = divmod(i, cols)
        sh.paste(Image.fromarray(arr).resize((tw, th), Image.Resampling.LANCZOS), (col*tw, r*(th+18)))
        dr.text((col*tw+4, r*(th+18)+th+2), lbl, fill=(255,240,170))
    sh.save(outp)
    print(f"Saved {os.path.basename(outp)} ({len(tiles)} tiles)", flush=True)

def enhance(im):
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(2.5, (6,6)).apply(l)
    return cv2.cvtColor(cv2.merge([l,a,b]), cv2.COLOR_LAB2RGB)

# 1. CAM1 01:50:15 - 01:50:48 (exact time CAM3 is being smashed!) every 1s (34 tiles)
c = av.open(os.path.join(ORIG, "cam1_01-50_01-55.dav"))
s = c.streams.video[0]
tiles = []
for fi, fr in enumerate(c.decode(s)):
    if fi > 48*25: break
    if fi >= 15*25 and (fi - 15*25) % 25 == 0:
        im = fr.to_ndarray(format="bgr24")[300:560, 1340:1580]
        tiles.append((f"f{fi:05d} 01:50:{fi/25:05.2f}", enhance(im)))
        if fi in (20*25, 30*25, 40*25):
            cv2.imwrite(os.path.join(OUT, f"cam1_01-50_f{fi:05d}_full.png"), fr.to_ndarray(format="bgr24"))
c.close()
save_grid(tiles, os.path.join(OUT, "cam1_pillar_during_cam3_attack_01-50-15_to_48.png"), cols=6, tw=240)

# 2. CAM1 01:48:10 - 01:48:50 (exact window around CAM7 01:48:37 arrival!) every 2s
c = av.open(os.path.join(ORIG, "cam1_01-45_01-50.dav"))
s = c.streams.video[0]
s.codec_context.skip_frame = "NONKEY"
tiles2 = []
for kf, fr in enumerate(c.decode(s)):
    sec = kf * 2
    if 190 <= sec <= 240:  # 01:48:10 to 01:49:00
        im = fr.to_ndarray(format="bgr24")[300:560, 1340:1580]
        mm, ss = divmod(sec, 60)
        tiles2.append((f"kf{kf} 01:{45+mm:02d}:{ss:02d}", enhance(im)))
c.close()
save_grid(tiles2, os.path.join(OUT, "cam1_pillar_01-48-10_to_01-49-00.png"), cols=6, tw=240)

# 3. Also compute pixel-diff variance inside pillar zone x=1420..1535, y=340..535 across 01:50:15-48 to prove movement vs static!
c = av.open(os.path.join(ORIG, "cam1_01-50_01-55.dav"))
s = c.streams.video[0]
prev = None; diffs = []
for fi, fr in enumerate(c.decode(s)):
    if fi > 48*25: break
    if fi >= 15*25 and fi % 5 == 0:
        g = cv2.cvtColor(fr.to_ndarray(format="bgr24")[340:535, 1420:1535], cv2.COLOR_BGR2GRAY).astype(np.float32)
        if prev is not None:
            diffs.append((fi/25.0, float(np.abs((g-g.mean())-(prev-prev.mean())).mean()), float(np.max(np.abs((g-g.mean())-(prev-prev.mean()))))))
        prev = g
c.close()
arr = np.array(diffs)
print(f"CAM1 pillar 01:50:15-48 movement: mean_mad={arr[:,1].mean():.2f}, max_mad={arr[:,1].max():.2f}, max_px={arr[:,2].max():.1f}")
for t, m, mx in sorted(diffs, key=lambda z: -z[2])[:5]:
    print(f"  01:50:{t:05.2f} mad={m:.2f} max_px={mx:.1f}")
