import os, av, cv2, numpy as np, pandas as pd
from PIL import Image, ImageDraw

PROJ = "/home/antigravity/CCTV_FORENSIC_PROJECT"
ORIG = os.path.join(PROJ, "originals")
OUT_C3_W1 = os.path.join(PROJ, "extracted_frames", "additional_cameras", "cam3_w1_01-50")
OUT_C3_W2 = os.path.join(PROJ, "extracted_frames", "additional_cameras", "cam3_w2_01-57")
OUT_SYNC = os.path.join(PROJ, "synchronized_frames")
OUT_CC = os.path.join(PROJ, "cross_camera_analysis")
for d in [OUT_C3_W1, OUT_C3_W2, OUT_SYNC]:
    os.makedirs(d, exist_ok=True)

# 1. Inspect CAM3 I-frame timeline to find EXACT start/end of every activity window
df = pd.read_csv(os.path.join(OUT_CC, "all8_cameras_iframe_scan.csv"))
c3 = df[(df["camera"] == "cam3") & ((df["td_frac"] > 0.005) | (df["new_edge_mean"] > 0.5))]
print("=== CAM3 ACTIVE I-FRAMES ===")
print(c3[["file", "est_frame_idx", "est_ts", "mean_luma", "td_mad", "td_frac", "hp_bg_frac", "new_edge_mean"]].to_string(index=False))

# Check CAM3 before/after light state change across ALL files (sample every 1500 frames = 60s)
c3_all = df[df["camera"] == "cam3"]
print("\n=== CAM3 BRIGHTNESS TRANSITIONS (mean_luma change > 3) ===")
c3_all = c3_all.sort_values(["file", "kf_idx"]).reset_index(drop=True)
c3_all["dl"] = c3_all["mean_luma"].diff().abs()
print(c3_all[c3_all["dl"] > 3.0][["file", "est_frame_idx", "est_ts", "mean_luma", "std_luma", "td_frac"]].to_string(index=False))

# 2. Extract CAM3 Window 1: cam3_01-50_01-55.dav (exact frames around transition, 1 fps overview + dense 25fps where motion happens)
def extract_contact(fn, f_start, f_end, step, out_dir, sheet_name, cols=6):
    c = av.open(os.path.join(ORIG, fn))
    s = c.streams.video[0]
    thumbs = []
    for fidx, fr in enumerate(c.decode(s)):
        if fidx > f_end: break
        if fidx >= f_start and (fidx - f_start) % step == 0:
            im = fr.to_ndarray(format="bgr24")
            cv2.imwrite(os.path.join(out_dir, f"{fn[:-4]}_f{fidx:05d}.png"), im)
            thumbs.append((fidx, cv2.cvtColor(cv2.resize(im, (320, 180)), cv2.COLOR_BGR2RGB)))
    c.close()
    if thumbs:
        rows = (len(thumbs) + cols - 1) // cols
        sh = Image.new("RGB", (cols*320, rows*198), (10,10,10))
        dr = ImageDraw.Draw(sh)
        for i, (fi, arr) in enumerate(thumbs):
            r, col = divmod(i, cols)
            sh.paste(Image.fromarray(arr), (col*320, r*198))
            dr.text((col*320+4, r*198+182), f"f{fi:05d} (+{fi/25:.1f}s)", fill=(240,240,240))
        sh.save(os.path.join(OUT_CC, sheet_name))
        print(f"Saved {sheet_name} ({len(thumbs)} frames)")

# Window 1: cam3_01-50_01-55.dav frames 300..1800 (01:50:12 to 01:51:12, step=25 -> 1Hz, 60 frames)
extract_contact("cam3_01-50_01-55.dav", 300, 1799, 25, OUT_C3_W1, "cam3_w1_01-50-12_to_01-51-12_1hz.png", cols=6)

# Window 2: cam3_01-55_02-00.dav frames 3000..4500 (01:57:00 to 01:58:00, step=25 -> 1Hz, 60 frames)
extract_contact("cam3_01-55_02-00.dav", 3000, 4499, 25, OUT_C3_W2, "cam3_w2_01-57-00_to_01-58-00_1hz.png", cols=6)

# 3. Also check synchronized frames across ALL 8 cameras at 01:50:30, 01:50:42, 01:57:30, 01:57:40!
sync_targets = [
    ("01-50_01-55", 750, "01-50-30"),
    ("01-50_01-55", 1050, "01-50-42"),
    ("01-55_02-00", 3750, "01-57-30"),
    ("01-55_02-00", 4000, "01-57-40"),
]
for seg, fi, label in sync_targets:
    sh = Image.new("RGB", (4*400, 2*245), (12,12,12))
    dr = ImageDraw.Draw(sh)
    for idx in range(8):
        cam = f"cam{idx+1}"
        fn = f"{cam}_{seg}.dav"
        c = av.open(os.path.join(ORIG, fn))
        s = c.streams.video[0]
        s.codec_context.skip_frame = "NONKEY"
        kf_want = fi // 50
        im = None
        for k, fr in enumerate(c.decode(s)):
            if k == kf_want:
                im = fr.to_ndarray(format="bgr24")
                break
        c.close()
        if im is None: continue
        r, col = divmod(idx, 4)
        sh.paste(Image.fromarray(cv2.cvtColor(cv2.resize(im, (400, 225)), cv2.COLOR_BGR2RGB)), (col*400, r*245))
        dr.text((col*400+6, r*245+227), f"{cam.upper()} {label}", fill=(240,240,240))
    sh.save(os.path.join(OUT_SYNC, f"sync_all8_{label}.png"))
print("Saved 4 synchronized 8-camera snapshots in synchronized_frames/!")

# 4. Also check CAM1, CAM4, CAM5, CAM6 around 01:45:00..01:47:00 and CAM1 02:04:36 (where the pole-like line appeared!)
cam1_check = os.path.join(OUT_CC, "cam1_02-04-36_check.png")
c = av.open(os.path.join(ORIG, "cam1_02-00_02-05.dav"))
s = c.streams.video[0]
s.codec_context.skip_frame = "NONKEY"
for k, fr in enumerate(c.decode(s)):
    if k == 138: # f6900 = 02:04:36
        cv2.imwrite(cam1_check, fr.to_ndarray(format="bgr24"))
        break
c.close()
print("Saved cam1_02-04-36_check.png!")
