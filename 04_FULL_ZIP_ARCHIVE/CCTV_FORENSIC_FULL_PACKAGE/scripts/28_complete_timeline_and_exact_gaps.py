import os, av, cv2, numpy as np
from PIL import Image, ImageDraw

PROJ = "/home/antigravity/CCTV_FORENSIC_PROJECT"
ORIG = os.path.join(PROJ, "originals")
OUT = os.path.join(PROJ, "cross_camera_analysis", "final_timeline_check")
os.makedirs(OUT, exist_ok=True)

def enhance_ir(bgr):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    p2, p98 = np.percentile(g, (1.5, 98.5))
    ge = np.clip((g - p2) * 255.0 / max(p98 - p2, 1.0), 0, 255).astype(np.uint8)
    return cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8,8)).apply(ge)

def enhance_bgr(im):
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(2.5, (6,6)).apply(l)
    return cv2.cvtColor(cv2.merge([l,a,b]), cv2.COLOR_LAB2RGB)

def save_sheet(tiles, outp, cols=10, tw=220):
    if not tiles: return
    th = int(tw * tiles[0][1].shape[0] / tiles[0][1].shape[1])
    rows = (len(tiles) + cols - 1) // cols
    sh = Image.new("RGB", (cols*tw, rows*(th+18)), (10,10,10))
    dr = ImageDraw.Draw(sh)
    for i, (lbl, arr) in enumerate(tiles):
        r, col = divmod(i, cols)
        sh.paste(Image.fromarray(arr).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS), (col*tw, r*(th+18)))
        dr.text((col*tw+4, r*(th+18)+th+2), lbl, fill=(255,240,170))
    sh.save(outp)
    print(f"Saved {os.path.basename(outp)} ({len(tiles)} tiles)", flush=True)

# 1. CAM7 yard crop every 10s from 01:40:00-02:14:00 (204 tiles? Too big -> every 12s for 01:50-02:10 = 100 tiles, plus 02:11-02:14 every 6s!)
# Actually use I-frames (every 2s), sample kf % 5 == 0 (every 10s) for 01:57-02:14 and 01:40-01:50!
def cam7_strip(file_list, kf_step, out_name):
    tiles = []
    for fn, base_s in file_list:
        c = av.open(os.path.join(ORIG, fn))
        s = c.streams.video[0]; s.codec_context.skip_frame = "NONKEY"
        for kf, fr in enumerate(c.decode(s)):
            if kf % kf_step == 0:
                im = fr.to_ndarray(format="bgr24")
                cl = enhance_ir(im)[520:1080, 480:1150]
                tot = base_s + kf*2
                h, rem = divmod(tot, 3600); m, ss = divmod(rem, 60)
                tiles.append((f"{int(h):02d}:{int(m):02d}:{int(ss):02d}", cl))
        c.close()
    save_sheet(tiles, os.path.join(OUT, out_name), cols=10, tw=200)

cam7_strip([
    ("cam7_01-50_01-55.dav", 1*3600+50*60),
    ("cam7_01-55_02-00.dav", 1*3600+55*60),
], kf_step=5, out_name="cam7_yard_01-50_to_02-00_every10s.png")

cam7_strip([
    ("cam7_02-00_02-05.dav", 2*3600+0*60),
    ("cam7_02-05_02-10.dav", 2*3600+5*60),
    ("cam7_02-10_02-14.dav", 2*3600+10*60),
], kf_step=5, out_name="cam7_yard_02-00_to_02-14_every10s.png")

# 2. CAM1 pillar exact departure window: 02:05:00 - 02:13:58 every 10s
tiles_c1 = []
for fn, base_s in [
    ("cam1_02-00_02-05.dav", 2*3600+0*60),
    ("cam1_02-05_02-10.dav", 2*3600+5*60),
    ("cam1_02-10_02-14.dav", 2*3600+10*60),
]:
    c = av.open(os.path.join(ORIG, fn))
    s = c.streams.video[0]; s.codec_context.skip_frame = "NONKEY"
    for kf, fr in enumerate(c.decode(s)):
        if kf % 5 == 0:
            im = fr.to_ndarray(format="bgr24")[300:560, 1340:1580]
            tot = base_s + kf*2
            h, rem = divmod(tot, 3600); m, ss = divmod(rem, 60)
            tiles_c1.append((f"{int(h):02d}:{int(m):02d}:{int(ss):02d}", enhance_bgr(im)))
    c.close()
save_sheet(tiles_c1, os.path.join(OUT, "cam1_pillar_02-00_to_02-14_every10s.png"), cols=10, tw=200)

# 3. Also check CAM7 02:10:01-04 & 02:10:33-36 & 02:10:47-53 exact sharpest frames saved at FULL 25fps!
d_exit = os.path.join(PROJ, "extracted_frames", "additional_cameras", "cam7_02-10_exit_25fps")
os.makedirs(d_exit, exist_ok=True)
c = av.open(os.path.join(ORIG, "cam7_02-10_02-14.dav"))
s = c.streams.video[0]
for fi, fr in enumerate(c.decode(s)):
    if fi > 55*25: break
    if (1*25 <= fi <= 4*25) or (32*25 <= fi <= 36*25) or (47*25 <= fi <= 53*25):
        cv2.imwrite(os.path.join(d_exit, f"cam7_02-10_f{fi:05d}.png"), fr.to_ndarray(format="bgr24"))
c.close()
print("Saved CAM7 02:10 lossless 25fps exit frames!", flush=True)
