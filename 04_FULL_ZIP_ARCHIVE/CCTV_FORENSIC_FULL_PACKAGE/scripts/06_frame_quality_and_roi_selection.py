import os, json, av, cv2, numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

PROJ = "/home/antigravity/CCTV_FORENSIC_PROJECT"
ORIG = os.path.join(PROJ, "originals")
OUT_QA = os.path.join(PROJ, "quality_analysis")
OUT_SEL = os.path.join(PROJ, "extracted_frames", "camera_01", "selected_sequences")
os.makedirs(OUT_SEL, exist_ok=True)

def estimate_noise_sigma(gray):
    # Immerkaer fast noise variance estimation kernel
    H, W = gray.shape
    M = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    conv = cv2.filter2D(gray.astype(np.float32), cv2.CV_32F, M)
    sigma = np.sum(np.abs(conv[1:-1, 1:-1])) * np.sqrt(0.5 * np.pi) / (6.0 * max(1, (W - 2) * (H - 2)))
    return float(sigma)

def blockiness_index(gray):
    # Mean abs gradient at 8px boundaries vs interior (HEVC/DCT grid proxy)
    g = gray.astype(np.float32)
    dh = np.abs(np.diff(g, axis=1))
    dv = np.abs(np.diff(g, axis=0))
    bh = dh[:, 7::8].mean() if dh.shape[1] > 8 else 0
    ih = np.delete(dh, np.s_[7::8], axis=1).mean() if dh.shape[1] > 8 else 1
    bv = dv[7::8, :].mean() if dv.shape[0] > 8 else 0
    iv = np.delete(dv, np.s_[7::8], axis=0).mean() if dv.shape[0] > 8 else 1
    return float(0.5 * (bh / max(ih, 1e-6) + bv / max(iv, 1e-6)))

def tenengrad(gray):
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    return float(np.mean(gx**2 + gy**2))

def fft_hf_ratio(gray):
    g = gray.astype(np.float32)
    h, w = g.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    f = np.fft.fftshift(np.fft.fft2(g * win))
    mag = np.abs(f)
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    r = np.sqrt((yy - cy)**2 + (xx - cx)**2)
    rmax = min(cx, cy)
    hf = mag[r > 0.25 * rmax].sum()
    tot = mag.sum() + 1e-9
    return float(hf / tot)

def score_frame(img, fidx, fn, is_key):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lap = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    ten = tenengrad(gray)
    noise = estimate_noise_sigma(gray)
    blk = blockiness_index(gray)
    hf = fft_hf_ratio(gray)
    mean_l = float(gray.mean())
    std_l = float(gray.std())
    clip_hi = float((gray >= 250).mean())
    clip_lo = float((gray <= 5).mean())
    # Fog/haze index on left-center foliage/trunk region (y=250..850, x=250..1200)
    foliage = gray[250:850, 250:1200]
    foliage_std = float(foliage.std())
    # Dark-channel median on foliage+ground (haze proxy: higher dark channel = heavier fog)
    dc = np.min(img[250:900, 200:1300], axis=2)
    dc_med = float(np.median(dc))
    return {
        "file": fn,
        "frame_idx": fidx,
        "is_keyframe_gop": bool(is_key),
        "lap_var": round(lap, 2),
        "tenengrad": round(ten, 2),
        "noise_sigma": round(noise, 4),
        "blockiness": round(blk, 4),
        "fft_hf_ratio": round(hf, 4),
        "mean_luma": round(mean_l, 2),
        "rms_contrast": round(std_l, 2),
        "foliage_contrast": round(foliage_std, 2),
        "haze_dark_channel_med": round(dc_med, 1),
        "clip_high_frac": round(clip_hi, 5),
        "clip_low_frac": round(clip_lo, 5),
    }

# Extract dense sequence A: Clear baseline GOP window (cam1_01-50_01-55.dav, frames 0..99, 4.0 s, includes 2 I-frames: 0, 50)
# Extract dense sequence B: Moderate-haze + clear contrast comparison (cam1_01-50_01-55.dav, frames 1450..1505, ~t=58..60s)
# Extract dense sequence C: Heavy fog/haze + AE-drop gate recovery (cam1_01-50_01-55.dav, frames 4500..4560, t=180..182.4s)
# Extract dense sequence D: Best-clarity clip 2 window (cam1_01-55_02-00.dav, frames 6000..6050, t=240..242s)
# Also score every I-frame in clip 1 and clip 2 (every 50th frame = 300 I-frames!)

seq_a_dir = os.path.join(OUT_SEL, "seqA_clear_01-50-00")
seq_c_dir = os.path.join(OUT_SEL, "seqC_hazy_01-53-00")
seq_d_dir = os.path.join(OUT_SEL, "seqD_clip2_01-59-00")
for d in [seq_a_dir, seq_c_dir, seq_d_dir]: os.makedirs(d, exist_ok=True)

rows = []
for clip_idx, fn in enumerate(["cam1_01-50_01-55.dav", "cam1_01-55_02-00.dav"]):
    c = av.open(os.path.join(ORIG, fn))
    s = c.streams.video[0]
    for fidx, frame in enumerate(c.decode(s)):
        is_key = (fidx % 50 == 0)
        want_save = None
        if clip_idx == 0 and 0 <= fidx < 60:
            want_save = seq_a_dir
        elif clip_idx == 0 and 4500 <= fidx < 4555:
            want_save = seq_c_dir
        elif clip_idx == 1 and 6000 <= fidx < 6055:
            want_save = seq_d_dir
            
        # Score all I-frames + dense windows
        if is_key or want_save is not None:
            img = frame.to_ndarray(format="bgr24")
            rows.append(score_frame(img, fidx, fn, is_key))
            if want_save is not None:
                cv2.imwrite(os.path.join(want_save, f"{fn[:-4]}_f{fidx:05d}.png"), img)
    c.close()
    print(f"Scored & extracted sequences from {fn}")

df = pd.DataFrame(rows)
# Normalized multi-criteria quality score (higher = sharper, cleaner, less haze, higher contrast)
def znorm(s):
    return (s - s.mean()) / (s.std() + 1e-9)

df["quality_score"] = (
    0.30 * znorm(df["lap_var"]) +
    0.25 * znorm(df["tenengrad"]) +
    0.20 * znorm(df["foliage_contrast"]) -
    0.15 * znorm(df["haze_dark_channel_med"]) -
    0.10 * znorm(df["noise_sigma"])
).round(4)

df = df.sort_values("quality_score", ascending=False)
df.to_csv(os.path.join(OUT_QA, "frame_quality_ranking.csv"), index=False)

print("\n=== TOP 15 HIGHEST-QUALITY FRAMES OVERALL ===")
print(df.head(15)[["file", "frame_idx", "is_keyframe_gop", "lap_var", "tenengrad", "noise_sigma", "blockiness", "foliage_contrast", "haze_dark_channel_med", "quality_score"]].to_string(index=False))

print("\n=== I-FRAME vs P-FRAME COMPARISON (SEQ A: clear 0..59) ===")
sa = df[(df["file"] == "cam1_01-50_01-55.dav") & (df["frame_idx"] < 60)].sort_values("frame_idx")
print(sa.groupby("is_keyframe_gop")[["lap_var", "tenengrad", "noise_sigma", "blockiness", "fft_hf_ratio", "quality_score"]].mean().round(4).to_string())

print("\n=== BOTTOM 10 (HEAVIEST HAZE / WORST QUALITY) I-FRAMES ===")
print(df[df["is_keyframe_gop"]].tail(10)[["file", "frame_idx", "lap_var", "foliage_contrast", "haze_dark_channel_med", "quality_score"]].to_string(index=False))

# Plot I-frame quality & haze over 10 minutes + GOP pumping in seqA
fig, axes = plt.subplots(2, 2, figsize=(14, 8))
ifr = df[df["is_keyframe_gop"]].copy()
ifr["global_s"] = np.where(ifr["file"].str.contains("01-50"), ifr["frame_idx"]/25.0, 300.0 + ifr["frame_idx"]/25.0)
ifr = ifr.sort_values("global_s")

axes[0,0].plot(ifr["global_s"], ifr["lap_var"], color="#1f77b4", lw=1.0)
axes[0,0].axvline(300, color="r", ls="--", alpha=0.5)
axes[0,0].set_title("I-Frame Sharpness (Laplacian Variance) Over 10 min")
axes[0,0].set_ylabel("Laplacian Var")
axes[0,0].grid(alpha=0.3)

axes[0,1].plot(ifr["global_s"], ifr["haze_dark_channel_med"], color="#ff7f0e", lw=1.0)
axes[0,1].axvline(300, color="r", ls="--", alpha=0.5)
axes[0,1].set_title("Atmospheric Veil / Fog Proxy (Dark Channel Median)")
axes[0,1].set_ylabel("Dark Channel (0-255)")
axes[0,1].grid(alpha=0.3)

axes[1,0].plot(sa["frame_idx"], sa["lap_var"], "o-", ms=3, color="#2ca02c")
axes[1,0].axvline(0, color="r", ls="--", alpha=0.6, label="I-frame (f0, f50)")
axes[1,0].axvline(50, color="r", ls="--", alpha=0.6)
axes[1,0].set_title("GOP Pumping: Sharpness Across Frames 0–59 (Clip 1)")
axes[1,0].set_xlabel("Frame Index")
axes[1,0].set_ylabel("Laplacian Var")
axes[1,0].legend()
axes[1,0].grid(alpha=0.3)

axes[1,1].plot(sa["frame_idx"], sa["fft_hf_ratio"], "o-", ms=3, color="#9467bd")
axes[1,1].axvline(0, color="r", ls="--", alpha=0.6)
axes[1,1].axvline(50, color="r", ls="--", alpha=0.6)
axes[1,1].set_title("GOP Pumping: FFT High-Frequency Energy (Frames 0–59)")
axes[1,1].set_xlabel("Frame Index")
axes[1,1].set_ylabel("HF Ratio")
axes[1,1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT_QA, "image_quality_and_gop_analysis.png"), dpi=150)

# Save annotated ROI reference map on best clear frame (f00000 or top frame)
best_fn = os.path.join(seq_a_dir, "cam1_01-50_01-55_f00000.png")
best_img = cv2.imread(best_fn)
rois = {
    "gate_alcove": (1500, 140, 380, 360),         # metal gate + brick wall + overhead light glare
    "door_stoop_shoes": (1760, 420, 160, 220),    # white door/lattice + shoes on step
    "gate_yunet_fp": (1690, 220, 160, 160),       # YuNet false-positive gate pattern (hallucination test)
    "tree_camera": (460, 270, 120, 120),          # distant white bullet camera mounted on tree
    "left_yard_chairs": (180, 740, 260, 280),     # chairs / objects in low-light shadow
}
vis = best_img.copy()
colors = [(0,255,0),(0,255,255),(0,0,255),(255,0,255),(255,165,0)]
for (name, (x,y,w,h)), col in zip(rois.items(), colors):
    cv2.rectangle(vis, (x,y), (x+w,y+h), col, 3)
    cv2.putText(vis, name, (x, max(25, y-8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
cv2.imwrite(os.path.join(OUT_QA, "roi_selection_map.png"), vis)
with open(os.path.join(OUT_QA, "roi_definitions.json"), "w") as f:
    json.dump(rois, f, indent=2)
print("Saved ROI map and quality plots!")
