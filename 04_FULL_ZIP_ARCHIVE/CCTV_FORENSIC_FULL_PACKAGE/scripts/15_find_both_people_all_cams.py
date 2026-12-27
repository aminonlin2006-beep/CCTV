import os, json, time, av, cv2, numpy as np, pandas as pd, onnxruntime as ort
from PIL import Image, ImageDraw

PROJ = "/home/antigravity/CCTV_FORENSIC_PROJECT"
ORIG = os.path.join(PROJ, "originals")
MODELS = os.path.join(PROJ, "models")
OUT_CC = os.path.join(PROJ, "cross_camera_analysis")
OUT_HITS = os.path.join(OUT_CC, "yolo_person_hits")
os.makedirs(OUT_HITS, exist_ok=True)

# Load YOLOv8s (higher recall for dark/foggy CCTV!) using 4 CPU threads
opts = ort.SessionOptions()
opts.intra_op_num_threads = 4
sess = ort.InferenceSession(os.path.join(MODELS, "yolov8s.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
inp_name = sess.get_inputs()[0].name

# Target COCO classes: 0=person, 1=bicycle, 2=car, 3=motorcycle, 5=bus, 7=truck
CLASS_NAMES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

def letterbox_rgb(img_bgr, size=640):
    h, w = img_bgr.shape[:2]
    r = min(size / w, size / h)
    nw, nh = int(round(w * r)), int(round(h * r))
    dw, dh = (size - nw) / 2, (size - nh) / 2
    rs = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    pad = cv2.copyMakeBorder(rs, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    rgb = cv2.cvtColor(pad, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.transpose(rgb, (2, 0, 1))[None, ...], r, dw, dh

def detect_yolo(img_bgr, conf_thresh=0.22, nms_iou=0.45):
    inp, r, dw, dh = letterbox_rgb(img_bgr, 640)
    pred = sess.run(None, {inp_name: inp})[0][0]  # (84, 8400)
    pred = pred.T  # (8400, 84)
    scores_all = pred[:, 4:]  # (8400, 80)
    # Filter only relevant classes
    cls_ids = list(CLASS_NAMES.keys())
    sub = scores_all[:, cls_ids]
    max_s = sub.max(axis=1)
    keep = max_s >= conf_thresh
    if not np.any(keep):
        return []
    boxes_xywh = pred[keep, :4]
    sub_k = sub[keep]
    c_idx = sub_k.argmax(axis=1)
    confs = sub_k[np.arange(len(c_idx)), c_idx]
    
    # Convert cx,cy,w,h -> x1,y1,w,h in original 1920x1080 coords
    cx, cy, bw, bh = boxes_xywh[:, 0], boxes_xywh[:, 1], boxes_xywh[:, 2], boxes_xywh[:, 3]
    x1 = (cx - bw/2 - dw) / r
    y1 = (cy - bh/2 - dh) / r
    ow = bw / r
    oh = bh / r
    cv_boxes = [[float(x1[i]), float(y1[i]), float(ow[i]), float(oh[i])] for i in range(len(confs))]
    idxs = cv2.dnn.NMSBoxes(cv_boxes, confs.tolist(), conf_thresh, nms_iou)
    out = []
    if len(idxs) > 0:
        for ii in idxs.flatten():
            cid = cls_ids[int(c_idx[ii])]
            bx, by, bbw, bbh = cv_boxes[ii]
            out.append({
                "cls": CLASS_NAMES[cid], "cls_id": cid, "conf": round(float(confs[ii]), 4),
                "x": round(max(0, bx), 1), "y": round(max(0, by), 1),
                "w": round(bbw, 1), "h": round(bbh, 1),
            })
    return out

# ---------------------------------------------------------
# Stage A: Scan ALL audio-spike frames across cam1, cam5, cam6, cam8
# ---------------------------------------------------------
print("=== STAGE A: Audio-spike moment visual check ===")
audio_targets = [
    ("cam1_01-45_01-50.dav", 182, "cam1_01-48-02_audio"),
    ("cam1_02-00_02-05.dav", 108, "cam1_02-01-48_audio"),
    ("cam5_01-50_01-55.dav", 182, "cam5_01-53-02_audio"),
    ("cam5_01-50_01-55.dav", 210, "cam5_01-53-30_audio"),
    ("cam5_01-50_01-55.dav", 274, "cam5_01-54-34_audio"),
    ("cam6_01-50_01-55.dav", 183, "cam6_01-53-03_audio"),
    ("cam6_01-50_01-55.dav", 278, "cam6_01-54-38_audio"),
    ("cam6_01-55_02-00.dav", 14,  "cam6_01-55-14_audio"),
    ("cam8_01-50_01-55.dav", 182, "cam8_01-53-02_audio"),
    ("cam8_01-50_01-55.dav", 275, "cam8_01-54-35_audio"),
]
a_thumbs = []
for fn, rel_s, tag in audio_targets:
    c = av.open(os.path.join(ORIG, fn))
    s = c.streams.video[0]
    s.codec_context.skip_frame = "NONKEY"
    kf_want = rel_s // 2
    im = None
    for k, fr in enumerate(c.decode(s)):
        if k == kf_want:
            im = fr.to_ndarray(format="bgr24")
            break
    c.close()
    if im is None: continue
    dets = detect_yolo(im, conf_thresh=0.18)
    vis = im.copy()
    for d in dets:
        cv2.rectangle(vis, (int(d["x"]), int(d["y"])), (int(d["x"]+d["w"]), int(d["y"]+d["h"])), (0,255,0), 3)
        cv2.putText(vis, f"{d['cls']} {d['conf']:.2f}", (int(d["x"]), max(25,int(d["y"])-6)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
    cv2.imwrite(os.path.join(OUT_HITS, f"AUDIO_{tag}.png"), vis)
    a_thumbs.append((f"{tag} ({len(dets)} det)", cv2.cvtColor(cv2.resize(vis, (400,225)), cv2.COLOR_BGR2RGB)))
    print(f"  AUDIO {tag}: {dets}")

if a_thumbs:
    sh = Image.new("RGB", (5*400, 2*245), (12,12,12))
    dr = ImageDraw.Draw(sh)
    for i, (lb, arr) in enumerate(a_thumbs):
        r, col = divmod(i, 5)
        sh.paste(Image.fromarray(arr), (col*400, r*245))
        dr.text((col*400+5, r*245+227), lb, fill=(240,240,240))
    sh.save(os.path.join(OUT_CC, "audio_spike_yolo_check.png"))

# ---------------------------------------------------------
# Stage B: Full YOLOv8s PERSON/VEHICLE Scan on ALL 7 other cameras (every 4th sec? NO — every I-frame that changed OR every 10s!)
# ---------------------------------------------------------
# Specifically check: for static cams (cam2, cam5, cam6) ANY pixel change p99.8 > 14 triggers YOLO!
# AND also scan cam1, cam4, cam7, cam8 on every 2nd I-frame (4s) — wait, let's check how fast!
# On 1920x1080 dark/foggy images, let's ALSO apply subtle contrast lift (alpha=1.25) when mean_luma < 75? Better: run raw + gamma-lift on cam6/cam2!
print("\n=== STAGE B: Full 8-camera YOLOv8s scan (smart motion gate + 20s heartbeat) ===")
cams = ["cam1", "cam2", "cam4", "cam5", "cam6", "cam7", "cam8"]
all_hits = []
stats_cam = {}
t_start = time.time()

for cam in cams:
    files = sorted(f for f in os.listdir(ORIG) if f.startswith(cam + "_") and f.endswith(".dav"))
    t_c = time.time()
    n_decoded = 0
    n_yolo = 0
    cam_hits = 0
    prev_sm = None
    # Build quick median bg from first file? Better: compare to previous frame with VERY sensitive local diff (p99.5 > 16 OR 5-frame heartbeat = 10s)
    # Wait: for cam5, cam6, cam2 (dark/static!), let's run on EVERY 2nd I-frame (4s) PLUS EVERY frame with p99.5 > 12!
    for fn in files:
        seg = fn.split("_")[1]
        hh, mm = map(int, seg.split("-"))
        c = av.open(os.path.join(ORIG, fn))
        s = c.streams.video[0]
        s.codec_context.skip_frame = "NONKEY"
        for kf, fr in enumerate(c.decode(s)):
            im = fr.to_ndarray(format="bgr24")
            n_decoded += 1
            gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            sm = cv2.resize(gray, (320, 180), interpolation=cv2.INTER_AREA).astype(np.float32)
            run_it = False
            if prev_sm is None:
                run_it = True
            else:
                d = np.abs(sm - prev_sm)
                # Mask OSD corners
                d[0:22, 220:320] = 0
                d[158:180, 0:110] = 0
                p995 = float(np.percentile(d, 99.5))
                if p995 > 12.0:
                    run_it = True
            # Heartbeat every 10th I-frame (20s) for all cams, or every 3rd (6s) for cam2/cam5/cam6
            hb = 3 if cam in ("cam2", "cam5", "cam6") else 8
            if kf % hb == 0:
                run_it = True
            prev_sm = sm
            if not run_it:
                continue
            
            n_yolo += 1
            dets = detect_yolo(im, conf_thresh=0.22)
            # For dark cam6/cam5, retry once with mild gamma lift only if no detection yet and p995 triggered
            if not dets and cam in ("cam5", "cam6") and kf % 2 == 0:
                lut = np.array([((i / 255.0) ** 0.72) * 255 for i in range(256)], dtype=np.uint8)
                im_g = cv2.LUT(im, lut)
                dets = detect_yolo(im_g, conf_thresh=0.22)
            
            if dets:
                t_tot = hh*3600 + mm*60 + kf*2
                th, rem = divmod(t_tot, 3600)
                tm, ts = divmod(rem, 60)
                ts_str = f"{th:02d}:{tm:02d}:{ts:02d}"
                for dd in dets:
                    # Exclude tiny static edge artifacts? Keep everything >= 0.22 to review visually!
                    all_hits.append({
                        "camera": cam, "file": fn, "kf_idx": kf, "est_frame_idx": kf*50,
                        "ts": ts_str, **dd
                    })
                    cam_hits += 1
                # Save best-confidence visual frame per timestamp (keep up to 40 per cam)
                best_d = max(dets, key=lambda x: x["conf"])
                if best_d["conf"] >= 0.30 and cam_hits <= 60:
                    vis = im.copy()
                    for dd in dets:
                        col = (0, 255, 0) if dd["cls"] == "person" else (0, 200, 255)
                        cv2.rectangle(vis, (int(dd["x"]), int(dd["y"])), (int(dd["x"]+dd["w"]), int(dd["y"]+dd["h"])), col, 3)
                        cv2.putText(vis, f"{dd['cls']} {dd['conf']:.2f}", (int(dd["x"]), max(25,int(dd["y"])-6)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)
                    cv2.imwrite(os.path.join(OUT_HITS, f"{cam}_{ts_str.replace(':','-')}_f{kf*50:05d}_{best_d['cls']}_{best_d['conf']:.2f}.png"), vis)
        c.close()
    stats_cam[cam] = {"decoded_iframes": n_decoded, "yolo_checked": n_yolo, "raw_hits": cam_hits, "elapsed_s": round(time.time()-t_c, 1)}
    print(f"  {cam}: decoded={n_decoded} yolo_checked={n_yolo} raw_hits={cam_hits} ({time.time()-t_c:.1f}s)")

hdf = pd.DataFrame(all_hits)
hdf.to_csv(os.path.join(OUT_CC, "all_cams_yolov8s_hits.csv"), index=False)
with open(os.path.join(OUT_CC, "all_cams_yolov8s_stats.json"), "w") as f:
    json.dump(stats_cam, f, indent=2)

print(f"\n=== TOTAL TIME: {time.time()-t_start:.1f}s | TOTAL HITS: {len(hdf)} ===")
if len(hdf) > 0:
    print("\n=== HITS BY CAMERA & CLASS ===")
    print(hdf.groupby(["camera", "cls"]).agg(count=("conf","count"), max_conf=("conf","max"), min_ts=("ts","min"), max_ts=("ts","max")).to_string())
    print("\n=== HIGH-CONF PERSON HITS (conf >= 0.30) ===")
    ph = hdf[(hdf["cls"]=="person") & (hdf["conf"]>=0.30)].sort_values(["camera","ts"])
    print(ph.to_string(index=False) if len(ph) > 0 else "None >= 0.30")
    print("\n=== ALL PERSON HITS (conf >= 0.22, top 50) ===")
    pa = hdf[hdf["cls"]=="person"].sort_values("conf", ascending=False).head(50)
    print(pa.to_string(index=False) if len(pa) > 0 else "None >= 0.22")
