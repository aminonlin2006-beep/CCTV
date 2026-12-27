import os, av, cv2, numpy as np
from PIL import Image, ImageDraw

PROJ = "/home/antigravity/CCTV_FORENSIC_PROJECT"
ORIG = os.path.join(PROJ, "originals")
OUT = os.path.join(PROJ, "cross_camera_analysis", "cam1_entry_exit")
os.makedirs(OUT, exist_ok=True)

def extract_sheet(fn, t_start_s, t_end_s, step, title, crop_box=None, base_hms=(1,40,0)):
    c = av.open(os.path.join(ORIG, fn))
    s = c.streams.video[0]
    f_start, f_end = int(t_start_s*25), int(t_end_s*25)
    tiles = []
    for fi, fr in enumerate(c.decode(s)):
        if fi > f_end: break
        if fi >= f_start and (fi - f_start) % step == 0:
            im = fr.to_ndarray(format="bgr24")
            if crop_box:
                x1,y1,x2,y2 = crop_box
                sub = im[y1:y2, x1:x2]
            else:
                sub = im
            sec_tot = base_hms[0]*3600 + base_hms[1]*60 + base_hms[2] + fi/25.0
            hh = int(sec_tot // 3600)
            mm = int((sec_tot % 3600) // 60)
            ss = sec_tot % 60
            tiles.append((f"f{fi:05d} {hh:02d}:{mm:02d}:{ss:05.2f}", cv2.cvtColor(sub, cv2.COLOR_BGR2RGB)))
    c.close()
    tw = min(480, tiles[0][1].shape[1]) if tiles else 480
    th = int(tw * tiles[0][1].shape[0] / tiles[0][1].shape[1]) if tiles else 270
    cols = 4
    rows = (len(tiles) + cols - 1) // cols
    sh = Image.new("RGB", (cols*tw, rows*(th+20)), (10,10,10))
    dr = ImageDraw.Draw(sh)
    for i, (lbl, arr) in enumerate(tiles):
        r, col = divmod(i, cols)
        im_p = Image.fromarray(arr).resize((tw, th), Image.Resampling.LANCZOS)
        sh.paste(im_p, (col*tw, r*(th+20)))
        dr.text((col*tw+4, r*(th+20)+th+3), lbl, fill=(255,240,180))
    outp = os.path.join(OUT, title)
    sh.save(outp)
    print(f"Saved {title} ({len(tiles)} tiles)")

# 1. CAM1 01:40:00 - 01:40:56 (check if person was already at brick corner or walked in!)
extract_sheet("cam1_01-40_01-45.dav", 0, 56, 75, "cam1_arrival_01-40_gap.png", crop_box=(1280,280,1620,580), base_hms=(1,40,0))

# 2. CAM1 01:47:54 - 01:48:10 (exact 01:48:01 bang! FULL right side + roof/lamp/alcove)
extract_sheet("cam1_01-45_01-50.dav", 174, 190, 12, "cam1_bang_01-48-01_right_full.png", crop_box=(1280,80,1920,620), base_hms=(1,45,0))

# 3. CAM1 02:01:40 - 02:01:56 (exact 02:01:48 audio + pframe burst! Full frame)
extract_sheet("cam1_02-00_02-05.dav", 100, 116, 15, "cam1_event_02-01-48_full.png", crop_box=None, base_hms=(2,0,0))

# 4. Also save full frame of CAM1 01:48:01 exact moment
c = av.open(os.path.join(ORIG, "cam1_01-45_01-50.dav"))
s = c.streams.video[0]
for fi, fr in enumerate(c.decode(s)):
    if fi in (4510, 4525, 4540, 4555):
        cv2.imwrite(os.path.join(OUT, f"cam1_01-48_f{fi:05d}.png"), fr.to_ndarray(format="bgr24"))
    if fi > 4560: break
c.close()

# 5. Also save full frame of CAM1 02:01:47-49
c = av.open(os.path.join(ORIG, "cam1_02-00_02-05.dav"))
s = c.streams.video[0]
for fi, fr in enumerate(c.decode(s)):
    if fi in (2680, 2700, 2703, 2710, 2725):
        cv2.imwrite(os.path.join(OUT, f"cam1_02-01_f{fi:05d}.png"), fr.to_ndarray(format="bgr24"))
    if fi > 2730: break
c.close()
print("Done!")
