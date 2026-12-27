import os, json, av, cv2, numpy as np, pandas as pd
from PIL import Image, ImageDraw

PROJ = "/home/antigravity/CCTV_FORENSIC_PROJECT"
ORIG = os.path.join(PROJ, "originals")
OUT_C3_DENSE1 = os.path.join(PROJ, "extracted_frames", "additional_cameras", "cam3_w1_dense_25fps")
OUT_C3_DENSE2 = os.path.join(PROJ, "extracted_frames", "additional_cameras", "cam3_w2_dense_25fps")
OUT_C1_POLE = os.path.join(PROJ, "extracted_frames", "camera_01", "pole_check_02-04")
OUT_FACES = os.path.join(PROJ, "face_regions", "cam3_detected")
OUT_CC = os.path.join(PROJ, "cross_camera_analysis")
for d in [OUT_C3_DENSE1, OUT_C3_DENSE2, OUT_C1_POLE, OUT_FACES]:
    os.makedirs(d, exist_ok=True)

# Load YuNet face detector (lower threshold 0.35 to ensure we don't miss partial/blurred intruder faces!)
yunet_path = os.path.join(PROJ, "models", "face_detection_yunet_2023mar.onnx")
det = cv2.FaceDetectorYN.create(yunet_path, "", (1920, 1080), score_threshold=0.35, nms_threshold=0.3, top_k=5000)

def scan_window_25fps(fn, f_start, f_end, out_dir, tag, save_all=True):
    print(f"=== Scanning {fn} frames {f_start}..{f_end} (25fps) ===")
    c = av.open(os.path.join(ORIG, fn))
    s = c.streams.video[0]
    metrics = []
    face_hits = []
    prev_g = None
    for fidx, fr in enumerate(c.decode(s)):
        if fidx > f_end: break
        if fidx < f_start: continue
        img = fr.to_ndarray(format="bgr24")
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        lap = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        mean_l = float(gray.mean())
        std_l = float(gray.std())
        diff_mad = float(np.abs(gray.astype(np.float32) - prev_g.astype(np.float32)).mean()) if prev_g is not None else 0.0
        prev_g = gray
        
        # Face detection at full 1920x1080!
        _, faces = det.detect(img)
        n_faces = 0 if faces is None else len(faces)
        max_conf = 0.0
        if faces is not None:
            for j, frow in enumerate(faces):
                x, y, w, h = frow[:4]
                conf = float(frow[14])
                max_conf = max(max_conf, conf)
                face_hits.append({
                    "tag": tag, "file": fn, "frame_idx": fidx, "pts": fr.pts,
                    "x": round(float(x),1), "y": round(float(y),1),
                    "w": round(float(w),1), "h": round(float(h),1),
                    "conf": round(conf, 4), "lap_full": round(lap, 2),
                })
                # Save padded crop for visual verification
                if conf >= 0.40:
                    xi, yi, wi, hi = int(x), int(y), int(w), int(h)
                    pad = max(wi, hi)
                    x1, y1 = max(0, xi - pad), max(0, yi - pad)
                    x2, y2 = min(1920, xi + wi + pad), min(1080, yi + hi + pad)
                    crop = img[y1:y2, x1:x2]
                    cv2.imwrite(os.path.join(OUT_FACES, f"{tag}_f{fidx:05d}_c{conf:.2f}_x{xi}_y{yi}_w{wi}h{hi}.png"), crop)
        
        if save_all:
            cv2.imwrite(os.path.join(out_dir, f"{fn[:-4]}_f{fidx:05d}.png"), img)
        metrics.append({
            "tag": tag, "file": fn, "frame_idx": fidx, "pts": fr.pts,
            "mean_luma": round(mean_l, 2), "std_luma": round(std_l, 2),
            "lap_var": round(lap, 2), "diff_mad": round(diff_mad, 3),
            "n_faces": n_faces, "max_face_conf": round(max_conf, 4),
        })
    c.close()
    print(f"  {tag}: {len(metrics)} frames decoded, {len(face_hits)} raw face detections")
    return metrics, face_hits

# 1. CAM3 Window 1: f00460..f01175 (01:50:18.4 to 01:50:47.0) — save ALL frames where action happens!
m1, fh1 = scan_window_25fps("cam3_01-50_01-55.dav", 460, 1175, OUT_C3_DENSE1, "cam3_w1", save_all=True)
# 2. CAM3 Window 2: f03675..f04025 (01:57:27.0 to 01:57:41.0)
m2, fh2 = scan_window_25fps("cam3_01-55_02-00.dav", 3675, 4025, OUT_C3_DENSE2, "cam3_w2", save_all=True)
# 3. CAM1 pole check: f06800..f07000 (02:04:32 to 02:04:40, step save just every 5th frame + check faces)
m3, fh3 = scan_window_25fps("cam1_02-00_02-05.dav", 6800, 6950, OUT_C1_POLE, "cam1_pole", save_all=False)
# Save 12 evenly spaced frames from cam1 pole check for visual sheet
c = av.open(os.path.join(ORIG, "cam1_02-00_02-05.dav"))
s = c.streams.video[0]
thumbs_p = []
for fidx, fr in enumerate(c.decode(s)):
    if fidx > 6960: break
    if 6800 <= fidx <= 6960 and (fidx - 6800) % 15 == 0:
        im = fr.to_ndarray(format="bgr24")
        cv2.imwrite(os.path.join(OUT_C1_POLE, f"cam1_02-00_02-05_f{fidx:05d}.png"), im)
        thumbs_p.append((fidx, cv2.cvtColor(cv2.resize(im, (360, 202)), cv2.COLOR_BGR2RGB)))
c.close()
if thumbs_p:
    sh = Image.new("RGB", (4*360, ((len(thumbs_p)+3)//4)*220), (10,10,10))
    dr = ImageDraw.Draw(sh)
    for i, (fi, arr) in enumerate(thumbs_p):
        r, col = divmod(i, 4)
        sh.paste(Image.fromarray(arr), (col*360, r*220))
        dr.text((col*360+4, r*220+204), f"cam1 f{fi:05d}", fill=(240,240,240))
    sh.save(os.path.join(OUT_CC, "cam1_pole_check_02-04.png"))

mdf = pd.DataFrame(m1 + m2 + m3)
mdf.to_csv(os.path.join(OUT_CC, "cam3_dense_metrics.csv"), index=False)
fdf = pd.DataFrame(fh1 + fh2 + fh3)
fdf.to_csv(os.path.join(OUT_CC, "cam3_dense_face_hits.csv"), index=False)

print("\n=== TOP FACE HITS (ALL SCANNED WINDOWS) ===")
if len(fdf) > 0:
    print(fdf.sort_values("conf", ascending=False).head(30).to_string(index=False))
else:
    print("Zero raw YuNet detections.")

# Build HIGH-DENSITY visual contact sheets of the key action sub-intervals in CAM3 Window 1!
# Sub-interval 1A: Shovel + hand reaching up (f00500..f00760, step=10 -> 2.5 fps, 27 frames!)
def make_sheet(in_dir, prefix, f_start, f_end, step, out_name, cols=6):
    thumbs = []
    for fi in range(f_start, f_end + 1, step):
        p = os.path.join(in_dir, f"{prefix}_f{fi:05d}.png")
        if os.path.exists(p):
            im = cv2.imread(p)
            thumbs.append((fi, cv2.cvtColor(cv2.resize(im, (320, 180)), cv2.COLOR_BGR2RGB)))
    if not thumbs: return
    rows = (len(thumbs) + cols - 1) // cols
    sh = Image.new("RGB", (cols*320, rows*198), (12,12,12))
    dr = ImageDraw.Draw(sh)
    for i, (fi, arr) in enumerate(thumbs):
        r, col = divmod(i, cols)
        sh.paste(Image.fromarray(arr), (col*320, r*198))
        dr.text((col*320+4, r*198+182), f"f{fi:05d} (+{fi/25:.2f}s)", fill=(240,240,240))
    sh.save(os.path.join(OUT_CC, out_name))
    print(f"Saved {out_name} ({len(thumbs)} tiles)")

make_sheet(OUT_C3_DENSE1, "cam3_01-50_01-55", 500, 760, 10, "cam3_w1A_shovel_approach_2.5fps.png", cols=6)
make_sheet(OUT_C3_DENSE1, "cam3_01-50_01-55", 760, 1140, 10, "cam3_w1B_camera_spin_2.5fps.png", cols=6)
make_sheet(OUT_C3_DENSE2, "cam3_01-55_02-00", 3675, 4000, 10, "cam3_w2_cover_attack_2.5fps.png", cols=6)
print("DONE DENSE CAM3 FORENSICS!")
