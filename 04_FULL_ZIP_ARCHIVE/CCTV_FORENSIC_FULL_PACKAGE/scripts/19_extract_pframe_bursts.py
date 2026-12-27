import os, av, cv2
from PIL import Image, ImageDraw

PROJ = "/home/antigravity/CCTV_FORENSIC_PROJECT"
ORIG = os.path.join(PROJ, "originals")
OUT = os.path.join(PROJ, "cross_camera_analysis", "pframe_bursts")
os.makedirs(OUT, exist_ok=True)

targets = [
    ("cam1_01-45_01-50.dav", 4353, "cam1_01-47-54"),
    ("cam1_01-45_01-50.dav", 6007, "cam1_01-49-00"),
    ("cam1_01-45_01-50.dav", 6707, "cam1_01-49-28"),
    ("cam1_01-55_02-00.dav", 4709, "cam1_01-58-08"),
    ("cam1_01-55_02-00.dav", 5197, "cam1_01-58-27"),
    ("cam1_02-00_02-05.dav", 2703, "cam1_02-01-48"),
    ("cam2_01-50_01-55.dav", 1653, "cam2_01-51-06"),
    ("cam2_01-55_02-00.dav", 4254, "cam2_01-57-50"),
    ("cam6_01-40_01-45.dav", 5204, "cam6_01-43-28"),
    ("cam6_01-45_01-50.dav", 5509, "cam6_01-48-40"),
    ("cam6_01-45_01-50.dav", 6803, "cam6_01-49-32"),
    ("cam6_01-50_01-55.dav", 1504, "cam6_01-51-00"),
    ("cam7_01-45_01-50.dav", 3949, "cam7_01-47-37"),
    ("cam7_01-55_02-00.dav", 3648, "cam7_01-57-25"),
    ("cam7_01-55_02-00.dav", 4449, "cam7_01-57-57"),
    ("cam7_01-55_02-00.dav", 6799, "cam7_01-59-31"),
    ("cam8_01-50_01-55.dav", 1178, "cam8_01-50-47"),
    ("cam8_01-50_01-55.dav", 2316, "cam8_01-51-32"),
    ("cam8_01-55_02-00.dav", 3549, "cam8_01-57-21"),
    ("cam8_01-55_02-00.dav", 3899, "cam8_01-57-35"),
]

# Group by file to decode each file only once!
by_file = {}
for fn, fi, lbl in targets:
    by_file.setdefault(fn, []).append((fi, lbl))

thumbs = []
for fn, tlist in sorted(by_file.items()):
    want = {fi: lbl for fi, lbl in tlist}
    max_f = max(want.keys())
    c = av.open(os.path.join(ORIG, fn))
    s = c.streams.video[0]
    for fidx, fr in enumerate(c.decode(s)):
        if fidx in want:
            lbl = want[fidx]
            im = fr.to_ndarray(format="bgr24")
            cv2.imwrite(os.path.join(OUT, f"{lbl}_f{fidx:05d}.png"), im)
            thumbs.append((f"{lbl} (f{fidx})", cv2.cvtColor(cv2.resize(im, (384,216)), cv2.COLOR_BGR2RGB)))
        if fidx >= max_f:
            break
    c.close()

thumbs.sort(key=lambda x: x[0])
cols = 4
rows = (len(thumbs) + cols - 1) // cols
sh = Image.new("RGB", (cols*384, rows*(216+20)), (10,10,10))
dr = ImageDraw.Draw(sh)
for i, (lb, arr) in enumerate(thumbs):
    r, col = divmod(i, cols)
    sh.paste(Image.fromarray(arr), (col*384, r*236))
    dr.text((col*384+5, r*236+218), lb, fill=(240,240,240))
sh.save(os.path.join(OUT, "all_pframe_bursts_sheet.png"))
print(f"Saved {len(thumbs)} burst frames -> all_pframe_bursts_sheet.png")
