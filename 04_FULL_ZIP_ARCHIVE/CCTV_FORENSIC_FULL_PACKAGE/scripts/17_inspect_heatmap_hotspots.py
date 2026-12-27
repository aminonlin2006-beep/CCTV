import os, json, av, cv2, numpy as np
from PIL import Image, ImageDraw

PROJ = "/home/antigravity/CCTV_FORENSIC_PROJECT"
ORIG = os.path.join(PROJ, "originals")
OUT_HS = os.path.join(PROJ, "cross_camera_analysis", "hotspot_frames")
os.makedirs(OUT_HS, exist_ok=True)

summary = json.load(open(os.path.join(PROJ, "cross_camera_analysis", "path_projections", "all8_path_projection_summary.json")))

# 1. Extract top 3 peak frames for every camera except cam3 (already analyzed!)
sheet = Image.new("RGB", (3*480, 7*(270+24)), (12,12,12))
dr = ImageDraw.Draw(sheet)
row_i = 0
for cam in ["cam1", "cam2", "cam4", "cam5", "cam6", "cam7", "cam8"]:
    peaks = summary[cam]["top5_peaks"][:3]
    for col_i, pk in enumerate(peaks):
        fn, kf, ts_s = pk["file"], int(pk["kf"]), pk["ts"]
        c = av.open(os.path.join(ORIG, fn))
        s = c.streams.video[0]
        s.codec_context.skip_frame = "NONKEY"
        im = None
        for k, fr in enumerate(c.decode(s)):
            if k == kf:
                im = fr.to_ndarray(format="bgr24")
                break
        c.close()
        if im is None: continue
        cv2.imwrite(os.path.join(OUT_HS, f"{cam}_{ts_s.replace(':','-')}_{fn[:-4]}_kf{kf}.png"), im)
        sheet.paste(Image.fromarray(cv2.cvtColor(cv2.resize(im, (480,270)), cv2.COLOR_BGR2RGB)), (col_i*480, row_i*294))
        dr.text((col_i*480+6, row_i*294+274), f"{cam.upper()} {ts_s} (p99.8={pk['p998']})", fill=(245,245,245))
    row_i += 1
sheet.save(os.path.join(OUT_HS, "all7_hotspot_peaks_sheet.png"))
print("Saved all7_hotspot_peaks_sheet.png!")

# 2. Specifically pinpoint the exact moment of the TWO bright red hotspots in cam1_path_heatmap.png:
#    Spot A: left yard bush/path (1920x1080: x=0..250, y=380..620)
#    Spot B: alcove brick wall corner (1920x1080: x=1440..1560, y=350..500)
#    Spot C: right gate doorway (1920x1080: x=1620..1860, y=240..480)
# Also scan cam1 01:40-02:14 frames AND print top timestamps per spot!
c1_files = sorted(f for f in os.listdir(ORIG) if f.startswith("cam1_") and f.endswith(".dav"))
ref_im = None
spot_records = {"left_bush": [], "alcove_corner": [], "gate_door": []}
for fn in c1_files:
    seg = fn.split("_")[1]
    hh, mm = map(int, seg.split("-"))
    c = av.open(os.path.join(ORIG, fn))
    s = c.streams.video[0]
    s.codec_context.skip_frame = "NONKEY"
    for kf, fr in enumerate(c.decode(s)):
        g = cv2.cvtColor(fr.to_ndarray(format="bgr24"), cv2.COLOR_BGR2GRAY).astype(np.float32)
        if ref_im is None:
            ref_im = g.copy()
            continue
        t_tot = hh*3600 + mm*60 + kf*2
        th, rem = divmod(t_tot, 3600); tm, ts = divmod(rem, 60)
        ts_s = f"{th:02d}:{tm:02d}:{ts:02d}"
        # Local diff relative to ref_im
        dA = float(np.abs(g[380:620, 0:250] - ref_im[380:620, 0:250]).mean())
        dB = float(np.abs(g[350:500, 1440:1560] - ref_im[350:500, 1440:1560]).mean())
        dC = float(np.abs(g[240:480, 1620:1860] - ref_im[240:480, 1620:1860]).mean())
        spot_records["left_bush"].append((dA, ts_s, fn, kf))
        spot_records["alcove_corner"].append((dB, ts_s, fn, kf))
        spot_records["gate_door"].append((dC, ts_s, fn, kf))
    c.close()

for kname, arr in spot_records.items():
    arr.sort(reverse=True)
    print(f"\n=== CAM1 SPOT: {kname} ===")
    for val, ts_s, fn, kf in arr[:8]:
        print(f"  {ts_s} ({fn} kf={kf}): mean_diff={val:.2f}")
