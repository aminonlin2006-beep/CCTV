import os, av, cv2, numpy as np
from PIL import Image, ImageDraw

PROJ = "/home/antigravity/CCTV_FORENSIC_PROJECT"
ORIG = os.path.join(PROJ, "originals")
OUT_QA = os.path.join(PROJ, "quality_analysis")
OUT_AUD = os.path.join(PROJ, "extracted_frames", "camera_01", "audio_peak_frames")
os.makedirs(OUT_AUD, exist_ok=True)

files = ["cam1_01-50_01-55.dav", "cam1_01-55_02-00.dav"]

# 1. Build 60-tile contact sheet: 1 frame every 10 seconds across entire 10 minutes (30 per clip)
thumbs = []
for clip_idx, fn in enumerate(files):
    c = av.open(os.path.join(ORIG, fn))
    s = c.streams.video[0]
    fidx = 0
    for frame in c.decode(s):
        if fidx % 250 == 0: # every 10s
            img = frame.to_ndarray(format="bgr24")
            rel_s = fidx // 25
            gs = clip_idx * 300 + rel_s
            mm, ss = divmod(rel_s, 60)
            base_m = 50 if clip_idx == 0 else 55
            label = f"01:{base_m+mm:02d}:{ss:02d} (f{fidx:04d})"
            thumbs.append((label, cv2.cvtColor(cv2.resize(img, (320, 180), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)))
        # Save frames around top loud audio spikes + sharp new-edge spikes (g=520s, g=590s)
        rel_s_f = fidx / 25.0
        audio_targets = (
            {212, 234, 235, 237, 243} if clip_idx == 0
            else {40, 70, 71, 102, 103, 220, 290}
        )
        if fidx % 25 == 0 and (fidx // 25) in audio_targets:
            img = frame.to_ndarray(format="bgr24")
            cv2.imwrite(os.path.join(OUT_AUD, f"{fn[:-4]}_rel{fidx//25:03d}s_f{fidx:05d}.png"), img)
        fidx += 1
    c.close()

cols, rows = 6, 10
tw, th = 320, 180
sheet = Image.new("RGB", (cols * tw, rows * (th + 18)), (10, 10, 10))
dr = ImageDraw.Draw(sheet)
for i, (lbl, arr) in enumerate(thumbs[:60]):
    r, col = divmod(i, cols)
    sheet.paste(Image.fromarray(arr), (col * tw, r * (th + 18)))
    dr.text((col * tw + 4, r * (th + 18) + th + 2), lbl, fill=(230, 230, 230))
out_sheet = os.path.join(OUT_QA, "full_10min_60tile_timeline.png")
sheet.save(out_sheet)
print("Saved:", out_sheet)

# Also make contact sheet of loud audio peak frames
afiles = sorted(f for f in os.listdir(OUT_AUD) if f.endswith(".png"))
if afiles:
    c2 = 4
    r2 = (len(afiles) + c2 - 1) // c2
    asheet = Image.new("RGB", (c2 * 400, r2 * 245), (10, 10, 10))
    da = ImageDraw.Draw(asheet)
    for i, af in enumerate(afiles):
        im = Image.open(os.path.join(OUT_AUD, af)).resize((400, 225), Image.Resampling.LANCZOS)
        r, col = divmod(i, c2)
        asheet.paste(im, (col * 400, r * 245))
        da.text((col * 400 + 5, r * 245 + 228), af, fill=(230, 230, 230))
    asheet.save(os.path.join(OUT_QA, "audio_peak_frames_sheet.png"))
    print("Saved audio peak sheet:", len(afiles), "frames")
