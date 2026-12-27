import os, glob, time, av, cv2, numpy as np
import pandas as pd
from PIL import Image, ImageDraw

PROJ = "/home/antigravity/CCTV_FORENSIC_PROJECT"
ORIG = os.path.join(PROJ, "originals")
OUT = os.path.join(PROJ, "cross_camera_analysis", "deep_anomaly_search")
os.makedirs(OUT, exist_ok=True)

# Camera wind/noise exclusion masks on 640x360 coordinates (only mask extreme static leaf/OSD areas)
def make_mask(cam, h=360, w=640):
    m = np.ones((h, w), dtype=np.uint8)
    # OSD top-right timestamp & bottom-left camera ID
    m[0:28, 490:640] = 0
    m[328:360, 0:150] = 0
    if cam == "cam4":
        # Heavy swaying hanging branches in upper half
        cv2.rectangle(m, (130, 0), (500, 145), 0, -1)
        cv2.rectangle(m, (490, 0), (640, 115), 0, -1)
        cv2.rectangle(m, (0, 0), (130, 65), 0, -1)
    elif cam == "cam7":
        # Bright IR leaf on extreme left edge
        cv2.rectangle(m, (0, 50), (55, 220), 0, -1)
    elif cam == "cam2":
        # Bright glare bulb on far right edge
        cv2.circle(m, (615, 95), 60, 0, -1)
    return m

def file_start_sec(fn):
    # e.g. cam1_01-45_01-50.dav -> 1*3600 + 45*60
    part = fn.split("_")[1]
    hh, mm = part.split("-")
    return int(hh)*3600 + int(mm)*60

def fmt_ts(sec):
    sec = int(round(sec))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"

def scan_camera(cam):
    t0 = time.time()
    files = sorted(glob.glob(os.path.join(ORIG, f"{cam}_*.dav")))
    print(f"\n=== Scanning {cam} ({len(files)} files) ===", flush=True)
    frames_hp = []
    frames_gray = []
    meta = []  # (abs_sec, fn, kf)

    # First pass: collect half/third-res frames (640x360) for all I-frames (~1020 total -> ~235 MB RAM max!)
    for fp in files:
        fn = os.path.basename(fp)
        base_s = file_start_sec(fn)
        c = av.open(fp)
        s = c.streams.video[0]
        s.codec_context.skip_frame = "NONKEY"
        for kf, fr in enumerate(c.decode(s)):
            arr = fr.to_ndarray(format="bgr24")
            small = cv2.resize(arr, (640, 360), interpolation=cv2.INTER_AREA)
            g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
            # High-pass to strip fog, glare, and uniform AGC drift
            hp = g - cv2.GaussianBlur(g, (0, 0), sigmaX=12.0)
            frames_hp.append(hp.astype(np.float16))
            frames_gray.append(g.astype(np.uint8))
            meta.append((base_s + kf*2.0, fn, kf))
        c.close()

    n = len(frames_hp)
    print(f"  Decoded {n} I-frames in {time.time()-t0:.1f}s", flush=True)

    # Build 34-min background median on high-pass frames (sample every 4th frame = ~255 frames -> very fast!)
    sample_idx = np.arange(0, n, 4)
    bg_hp = np.median(np.stack([frames_hp[i].astype(np.float32) for i in sample_idx], axis=0), axis=0)
    bg_gray = np.median(np.stack([frames_gray[i].astype(np.float32) for i in sample_idx], axis=0), axis=0).astype(np.uint8)

    mask = make_mask(cam)
    mask_f = mask.astype(np.float32)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    rows = []
    # Also compute pixel-wise max abs diff vs bg across compact blobs
    for i in range(n):
        hp = frames_hp[i].astype(np.float32)
        # 1. Diff vs 34-min median (catches loitering/stationary people + moved objects + open gates)
        d_bg = np.abs(hp - bg_hp) * mask_f
        # Normalize local fog contrast attenuation roughly by global std ratio
        # (use conservative clipping instead of dividing by tiny std)
        _, b_bg = cv2.threshold(d_bg, 10.0, 255, cv2.THRESH_BINARY)
        b_bg = cv2.morphologyEx(b_bg.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
        b_bg = cv2.morphologyEx(b_bg, cv2.MORPH_CLOSE, kernel)
        num_bg, lbl_bg, stats_bg, _ = cv2.connectedComponentsWithStats(b_bg)

        best_bg_score, best_bg_box, best_bg_area = 0.0, (0,0,0,0), 0
        for cid in range(1, num_bg):
            area = int(stats_bg[cid, cv2.CC_STAT_AREA])
            if 50 <= area <= 25000:
                x, y, bw, bh = [int(stats_bg[cid, k]) for k in (0,1,2,3)]
                # Energy = mean excess diff * sqrt(area) (favors strong compact objects like people!)
                sub_d = d_bg[y:y+bh, x:x+bw]
                sub_m = (lbl_bg[y:y+bh, x:x+bw] == cid)
                energy = float(sub_d[sub_m].mean() * np.sqrt(area))
                if energy > best_bg_score:
                    best_bg_score = energy
                    best_bg_box = (x, y, x+bw, y+bh)
                    best_bg_area = area

        # 2. Step-diff vs neighbor frame (i-1) (catches fast movers even if whole bg changed!)
        best_st_score, best_st_box, best_st_area = 0.0, (0,0,0,0), 0
        if i > 0:
            hp_prev = frames_hp[i-1].astype(np.float32)
            d_st = np.abs(hp - hp_prev) * mask_f
            _, b_st = cv2.threshold(d_st, 12.0, 255, cv2.THRESH_BINARY)
            b_st = cv2.morphologyEx(b_st.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
            b_st = cv2.morphologyEx(b_st, cv2.MORPH_CLOSE, kernel)
            num_st, lbl_st, stats_st, _ = cv2.connectedComponentsWithStats(b_st)
            for cid in range(1, num_st):
                area = int(stats_st[cid, cv2.CC_STAT_AREA])
                if 35 <= area <= 25000:
                    x, y, bw, bh = [int(stats_st[cid, k]) for k in (0,1,2,3)]
                    sub_d = d_st[y:y+bh, x:x+bw]
                    sub_m = (lbl_st[y:y+bh, x:x+bw] == cid)
                    energy = float(sub_d[sub_m].mean() * np.sqrt(area))
                    if energy > best_st_score:
                        best_st_score = energy
                        best_st_box = (x, y, x+bw, y+bh)
                        best_st_area = area

        abs_s, fn, kf = meta[i]
        rows.append({
            "cam": cam, "idx": i, "ts": fmt_ts(abs_s), "abs_s": abs_s,
            "file": fn, "kf": kf,
            "bg_score": best_bg_score, "bg_area": best_bg_area,
            "bg_x1": best_bg_box[0], "bg_y1": best_bg_box[1], "bg_x2": best_bg_box[2], "bg_y2": best_bg_box[3],
            "st_score": best_st_score, "st_area": best_st_area,
            "st_x1": best_st_box[0], "st_y1": best_st_box[1], "st_x2": best_st_box[2], "st_y2": best_st_box[3],
        })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, f"{cam}_anomaly_scores.csv"), index=False)

    # Pick top 12 temporally separated (min 14s apart) step-diff peaks AND top 12 bg-diff peaks
    def top_peaks(col, k=12, min_gap_s=14):
        chosen = []
        for _, r in df.sort_values(col, ascending=False).iterrows():
            if all(abs(r["abs_s"] - c["abs_s"]) >= min_gap_s for c in chosen):
                chosen.append(r)
                if len(chosen) >= k: break
        return chosen

    st_peaks = top_peaks("st_score", 12, 16)
    bg_peaks = top_peaks("bg_score", 12, 24)

    # Build visual contact sheet: 4 cols x 6 rows (top 12 step-diff + top 12 bg-diff) with red bbox + diff inset
    def make_sheet(peaks, mode, out_name):
        tw, th = 480, 270
        cols, rows_n = 4, 3
        sh = Image.new("RGB", (cols*tw, rows_n*(th+22)), (12, 12, 12))
        dr = ImageDraw.Draw(sh)
        for j, r in enumerate(peaks):
            idx = int(r["idx"])
            g = frames_gray[idx]
            # Boost contrast gently for dark outdoor night frames
            p2, p98 = np.percentile(g, (2, 98))
            if p98 - p2 < 120:
                g_vis = np.clip((g - p2) * (255.0 / max(p98 - p2, 1.0)), 0, 255).astype(np.uint8)
            else:
                g_vis = g
            # Convert to BGR and overlay red heat where |hp - ref| > 10
            vis = cv2.cvtColor(g_vis, cv2.COLOR_GRAY2BGR)
            if mode == "st":
                ref = frames_hp[max(idx-1, 0)].astype(np.float32)
                x1,y1,x2,y2 = int(r["st_x1"]), int(r["st_y1"]), int(r["st_x2"]), int(r["st_y2"])
                sc = r["st_score"]; ar = int(r["st_area"])
            else:
                ref = bg_hp
                x1,y1,x2,y2 = int(r["bg_x1"]), int(r["bg_y1"]), int(r["bg_x2"]), int(r["bg_y2"])
                sc = r["bg_score"]; ar = int(r["bg_area"])
            d_map = np.abs(frames_hp[idx].astype(np.float32) - ref) * mask_f
            hot = d_map > 12.0
            vis[hot, 2] = np.clip(vis[hot, 2].astype(np.int32) + 120, 0, 255).astype(np.uint8)
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 255), 2)
            vis_r = cv2.resize(vis, (tw, th))
            rr, cc = divmod(j, cols)
            sh.paste(Image.fromarray(cv2.cvtColor(vis_r, cv2.COLOR_BGR2RGB)), (cc*tw, rr*(th+22)))
            dr.text((cc*tw+4, rr*(th+22)+th+4), f"{cam.upper()} {r['ts']} kf{int(r['kf'])} {mode}={sc:.0f} a={ar}", fill=(255, 240, 170))
        sh.save(os.path.join(OUT, out_name))

    make_sheet(st_peaks, "st", f"{cam}_top12_step_anomalies.png")
    make_sheet(bg_peaks, "bg", f"{cam}_top12_bg_anomalies.png")

    print(f"  {cam} DONE in {time.time()-t0:.1f}s | top st_score={df['st_score'].max():.1f} @ {df.loc[df['st_score'].idxmax(),'ts']} | top bg_score={df['bg_score'].max():.1f} @ {df.loc[df['bg_score'].idxmax(),'ts']}", flush=True)
    for r in st_peaks[:5]:
        print(f"    ST {r['ts']} sc={r['st_score']:6.1f} area={int(r['st_area']):5d} box=({int(r['st_x1'])},{int(r['st_y1'])}-{int(r['st_x2'])},{int(r['st_y2'])})", flush=True)
    for r in bg_peaks[:5]:
        print(f"    BG {r['ts']} sc={r['bg_score']:6.1f} area={int(r['bg_area']):5d} box=({int(r['bg_x1'])},{int(r['bg_y1'])}-{int(r['bg_x2'])},{int(r['bg_y2'])})", flush=True)

    # Free RAM
    del frames_hp, frames_gray
    return df

if __name__ == "__main__":
    # Scan the 6 unexplored cameras FIRST + cam1 (for exit/other areas outside alcove)
    target_cams = ["cam6", "cam5", "cam2", "cam7", "cam4", "cam8", "cam1"]
    all_dfs = []
    for cam in target_cams:
        all_dfs.append(scan_camera(cam))
    pd.concat(all_dfs, ignore_index=True).to_csv(os.path.join(OUT, "all7_anomaly_scores.csv"), index=False)
    print("\nALL 7 CAMERAS COMPLETE!", flush=True)
