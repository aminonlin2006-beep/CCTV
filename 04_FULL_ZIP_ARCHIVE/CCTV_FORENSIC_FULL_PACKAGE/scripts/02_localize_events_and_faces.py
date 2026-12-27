import os, json, av, cv2, numpy as np, pandas as pd
from PIL import Image, ImageDraw, ImageFont

PROJ = "/home/antigravity/CCTV_FORENSIC_PROJECT"
ORIG = os.path.join(PROJ, "originals")
OUT_PEAKS = os.path.join(PROJ, "extracted_frames", "camera_01", "motion_peaks")
OUT_QA = os.path.join(PROJ, "quality_analysis")
os.makedirs(OUT_PEAKS, exist_ok=True)

# 1. Load YuNet face detector
yunet_path = os.path.join(PROJ, "models", "face_detection_yunet_2023mar.onnx")
det = cv2.FaceDetectorYN.create(yunet_path, "", (1920, 1080), score_threshold=0.45, nms_threshold=0.3, top_k=5000)

# Also build median background model from t=0..100s (clear baseline) at 1Hz? Better: compare every 1s frame against clear f00000
files = ["cam1_01-50_01-55.dav", "cam1_01-55_02-00.dav"]

# Peak seconds to inspect visually
df_m = pd.read_csv(os.path.join(OUT_QA, "full_frame_motion_scan.csv"))

# Also find localized foreground changes by normalizing luminance and comparing to clear background (t=0s)
# AND scan every 0.5s (every 12-13 frames) with YuNet face detector across BOTH clips (1200 frames total!)
# First decode every 25th frame (1 Hz = 600 frames) and save clear reference + run YuNet + background diff

clear_bg = None
face_hits = []
bg_diff_rows = []

for clip_idx, fn in enumerate(files):
    path = os.path.join(ORIG, fn)
    container = av.open(path)
    stream = container.streams.video[0]
    stream.thread_type = "AUTO"
    fidx = 0
    for frame in container.decode(stream):
        # Grab clear background from clip 0 frame 0
        if clip_idx == 0 and fidx == 0:
            img0 = frame.to_ndarray(format="bgr24")
            clear_bg = cv2.cvtColor(img0, cv2.COLOR_BGR2GRAY).astype(np.float32)
            # Zero-mean unit-var normalize? Better: save clear small
            clear_small = cv2.resize(clear_bg, (480, 270), interpolation=cv2.INTER_AREA)
        
        if fidx % 25 == 0: # 1 Hz scan across entire 10 minutes!
            img = frame.to_ndarray(format="bgr24")
            rel_s = fidx // 25
            global_s = clip_idx * 300 + rel_s
            
            # Run YuNet on full 1920x1080
            _, faces = det.detect(img)
            if faces is not None and len(faces) > 0:
                for frow in faces:
                    x, y, w, h = frow[:4]
                    conf = float(frow[14])
                    face_hits.append({
                        "file": fn,
                        "clip_idx": clip_idx,
                        "frame_idx": fidx,
                        "rel_s": rel_s,
                        "global_s": global_s,
                        "x": round(float(x), 1),
                        "y": round(float(y), 1),
                        "w": round(float(w), 1),
                        "h": round(float(h), 1),
                        "conf": round(conf, 4),
                    })
            
            # Also check structural / gradient diff vs clear baseline (robust to fog/haze veil!)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(gray, (480, 270), interpolation=cv2.INTER_AREA).astype(np.float32)
            # High-pass (subtract blurred) to suppress smooth fog/veil!
            hp_cur = small - cv2.GaussianBlur(small, (31, 31), 0)
            hp_ref = clear_small - cv2.GaussianBlur(clear_small, (31, 31), 0)
            hp_diff = np.abs(hp_cur - hp_ref)
            # Exclude OSD corners (top-right and bottom-left)
            hp_diff[0:30, 340:480] = 0
            hp_diff[240:270, 0:150] = 0
            
            # Specifically check driveway / gate walkway region (right half: x=1000..1900, y=150..1050 -> scaled 250..475, 37..262)
            walkway_diff = hp_diff[37:262, 250:475]
            # Threshold for strong local structure change (person/vehicle/door opening)
            local_chg = float((walkway_diff > 20.0).mean())
            walkway_mean = float(walkway_diff.mean())
            global_hp_mean = float(hp_diff.mean())
            
            # Contrast / fog metric (std of luma on left tree/background region)
            fog_std = float(small[80:220, 60:260].std())
            
            # Also compute mean/p99 in gate area (right upper alcove: x=1450..1850, y=100..450 -> scaled 362..462, 25..112)
            gate_diff = float(hp_diff[25:112, 362:462].mean())
            
            bg_diff_rows.append({
                "file": fn,
                "clip_idx": clip_idx,
                "frame_idx": fidx,
                "rel_s": rel_s,
                "global_s": global_s,
                "global_hp_diff": round(global_hp_mean, 3),
                "walkway_hp_diff": round(walkway_mean, 3),
                "walkway_strong_frac": round(local_chg, 5),
                "gate_hp_diff": round(gate_diff, 3),
                "fog_contrast_std": round(fog_std, 2),
                "face_count": 0 if faces is None else int(len(faces)),
            })
            
            # Save peak motion frames for visual verification
            if global_s in {10, 60, 120, 142, 166, 212, 221, 242, 288, 299, 325, 365, 426, 456, 490, 520, 574}:
                cv2.imwrite(os.path.join(OUT_PEAKS, f"g{global_s:03d}s_{fn[:-4]}_f{fidx:05d}.png"), img)
                
        fidx += 1
    container.close()
    print(f"Done 1Hz bg-diff + YuNet face scan for {fn} ({fidx} frames)")

bdf = pd.DataFrame(bg_diff_rows)
bdf.to_csv(os.path.join(OUT_QA, "fog_robust_event_scan_1hz.csv"), index=False)
fdf = pd.DataFrame(face_hits)
fdf.to_csv(os.path.join(OUT_QA, "yunet_face_hits_1hz.csv"), index=False)

print("=== YUNET FACE HITS (1Hz) ===")
print(f"Total detections: {len(fdf)}")
if len(fdf) > 0:
    print(fdf.sort_values("conf", ascending=False).head(30).to_string(index=False))

print("\n=== TOP 20 WALKWAY HIGH-PASS STRUCTURAL DIFF SECONDS ===")
print(bdf.sort_values("walkway_strong_frac", ascending=False).head(20).to_string(index=False))

print("\n=== TOP 15 GATE ALCOVE DIFF SECONDS ===")
print(bdf.sort_values("gate_hp_diff", ascending=False).head(15).to_string(index=False))

print("\n=== TOP 15 OVERALL HIGH-PASS DIFF SECONDS ===")
print(bdf.sort_values("global_hp_diff", ascending=False).head(15).to_string(index=False))

# Create contact sheet of saved peak frames
imgs = sorted(f for f in os.listdir(OUT_PEAKS) if f.endswith(".png"))
if imgs:
    cols = 4
    rows = (len(imgs) + cols - 1) // cols
    tw, th = 480, 270
    sheet = Image.new("RGB", (cols * tw, rows * (th + 22)), (15, 15, 15))
    draw = ImageDraw.Draw(sheet)
    for i, fn in enumerate(imgs):
        im = Image.open(os.path.join(OUT_PEAKS, fn)).resize((tw, th), Image.Resampling.LANCZOS)
        r, c = divmod(i, cols)
        sheet.paste(im, (c * tw, r * (th + 22)))
        draw.text((c * tw + 6, r * (th + 22) + th + 4), fn, fill=(230, 230, 230))
    sheet.save(os.path.join(OUT_QA, "motion_peaks_contact_sheet.png"))
    print("Saved contact sheet:", os.path.join(OUT_QA, "motion_peaks_contact_sheet.png"))
