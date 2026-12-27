import os, json, av, cv2, numpy as np, pandas as pd
from PIL import Image, ImageDraw

PROJ = "/home/antigravity/CCTV_FORENSIC_PROJECT"
ORIG = os.path.join(PROJ, "originals")
OUT_QA = os.path.join(PROJ, "quality_analysis")
OUT_CAND = os.path.join(PROJ, "extracted_frames", "camera_01", "top_candidates")
os.makedirs(OUT_CAND, exist_ok=True)

# 1. Extract the exact YuNet hits AND the top fog-robust structural diff frames + visualize boxes
targets = {
    ("cam1_01-50_01-55.dav", 50): "yunet_hit_g002s_wallcheck",
    ("cam1_01-50_01-55.dav", 1950): "yunet_hit_g078s_lowerright",
    ("cam1_01-50_01-55.dav", 4550): "top_hp_diff_g182s",
    ("cam1_01-50_01-55.dav", 4575): "top_hp_diff_g183s",
    ("cam1_01-50_01-55.dav", 3575): "top_gate_g143s",
    ("cam1_01-50_01-55.dav", 6200): "top_gate_g248s",
    ("cam1_01-50_01-55.dav", 6750): "top_walk_g270s",
    ("cam1_01-50_01-55.dav", 7125): "yunet_hit_g285s_gate",
    ("cam1_01-55_02-00.dav", 50): "top_walk_g302s",
    ("cam1_01-55_02-00.dav", 400): "top_gate_g316s",
    ("cam1_01-55_02-00.dav", 425): "top_walk_g317s",
    ("cam1_01-55_02-00.dav", 3125): "top_gate_g425s",
    ("cam1_01-55_02-00.dav", 3650): "yunet_hit_g446s_gate",
    ("cam1_01-55_02-00.dav", 3950): "top_walk_g458s",
}

for fn in ["cam1_01-50_01-55.dav", "cam1_01-55_02-00.dav"]:
    wanted = {fidx: lbl for (f, fidx), lbl in targets.items() if f == fn}
    if not wanted: continue
    container = av.open(os.path.join(ORIG, fn))
    stream = container.streams.video[0]
    stream.thread_type = "AUTO"
    fidx = 0
    max_w = max(wanted.keys())
    for frame in container.decode(stream):
        if fidx in wanted:
            img = frame.to_ndarray(format="bgr24")
            cv2.imwrite(os.path.join(OUT_CAND, f"{fn[:-4]}_f{fidx:05d}_{wanted[fidx]}.png"), img)
        if fidx >= max_w:
            break
        fidx += 1
    container.close()

# 2. Save zoomed crops of all 3 YuNet detection locations to verify real face vs pareidolia
yunet_crops = [
    ("cam1_01-50_01-55_f00050_yunet_hit_g002s_wallcheck.png", 1873, 359, 17, 21, "crop_wall_1873_359"),
    ("cam1_01-50_01-55_f01950_yunet_hit_g078s_lowerright.png", 1686, 855, 61, 89, "crop_lowerright_1686_855"),
    ("cam1_01-55_02-00_f03650_yunet_hit_g446s_gate.png", 1756, 285, 36, 43, "crop_gate_1756_285"),
]
crop_imgs = []
for fn, x, y, w, h, lbl in yunet_crops:
    im = cv2.imread(os.path.join(OUT_CAND, fn))
    pad = max(w, h)
    x1, y1 = max(0, x - pad), max(0, y - pad)
    x2, y2 = min(1920, x + w + pad), min(1080, y + h + pad)
    c = im[y1:y2, x1:x2].copy()
    cv2.rectangle(c, (x - x1, y - y1), (x - x1 + w, y - y1 + h), (0, 255, 0), 2)
    cv2.imwrite(os.path.join(OUT_QA, f"{lbl}.png"), cv2.resize(c, (320, 320), interpolation=cv2.INTER_NEAREST))
    crop_imgs.append((lbl, cv2.cvtColor(cv2.resize(c, (320, 320), interpolation=cv2.INTER_NEAREST), cv2.COLOR_BGR2RGB)))

sheet = Image.new("RGB", (3 * 330, 360), (20, 20, 20))
draw = ImageDraw.Draw(sheet)
for i, (lbl, arr) in enumerate(crop_imgs):
    sheet.paste(Image.fromarray(arr), (i * 330 + 5, 5))
    draw.text((i * 330 + 10, 332), lbl, fill=(240, 240, 240))
sheet.save(os.path.join(OUT_QA, "yunet_hits_verification.png"))

# 3. Also make a contact sheet of the top structural diff frames
cand_files = sorted(f for f in os.listdir(OUT_CAND) if f.endswith(".png") and "top_" in f)
cols = 4
rows = (len(cand_files) + cols - 1) // cols
tw, th = 480, 270
cs = Image.new("RGB", (cols * tw, rows * (th + 22)), (15, 15, 15))
d2 = ImageDraw.Draw(cs)
for i, fn in enumerate(cand_files):
    im = Image.open(os.path.join(OUT_CAND, fn)).resize((tw, th), Image.Resampling.LANCZOS)
    r, c = divmod(i, cols)
    cs.paste(im, (c * tw, r * (th + 22)))
    d2.text((c * tw + 6, r * (th + 22) + th + 4), fn, fill=(230, 230, 230))
cs.save(os.path.join(OUT_QA, "top_structural_diff_sheet.png"))

# 4. Also check localized sharp foreground blobs across BOTH videos at 1Hz (saved from step 2? Let's just run fast MOG2/frame-to-frame check on every 10th frame = 2.5Hz!)
print("Saved verification sheets OK")
