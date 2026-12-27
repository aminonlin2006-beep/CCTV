# Frame Selection & Quality Ranking Report

**Full Ranking CSV:** [`quality_analysis/frame_quality_ranking.csv`](file:///home/antigravity/CCTV_FORENSIC_PROJECT/quality_analysis/frame_quality_ranking.csv)  
**Motion Scan CSV:** [`quality_analysis/full_frame_motion_scan.csv`](file:///home/antigravity/CCTV_FORENSIC_PROJECT/quality_analysis/full_frame_motion_scan.csv)  
**ROI Map:** [`quality_analysis/roi_selection_map.png`](file:///home/antigravity/CCTV_FORENSIC_PROJECT/quality_analysis/roi_selection_map.png)

## Extraction Strategy

Rather than blindly dumping all 15,000 frames as lossless PNGs, a two-stage strategy was executed:
1. **Stage 1 (Timeline Scan):** Decoded all 15,000 frames at 320×180 grayscale to measure frame-to-frame motion, exact/near duplicates, luminance, and 2.0 s GOP pumping; followed by a 1 Hz fog-robust high-pass scan + full-res 1920×1080 **YuNet** face detection pass, a 5 Hz fog-invariant new-edge object scan (3,000 frames), and an 8 kHz audio RMS energy scan.
2. **Stage 2 (Targeted Lossless PNG Extraction):** Extracted lossless PNG frames for:
   - All 300 I-frames scored quantitatively across both clips (`0..298 s` and `300..598 s`).
   - Dense sequences:
     - `seqA_clear_01-50-00` (`f00000–f00059`, clip 1) — GOP pumping baseline.
     - `seqBest_f1900` (`f01900–f01924`, clip 1, `01:51:16Z`) — **highest-quality sequence overall**.
     - `seqC_hazy_01-53-00` (`f04500–f04554`, clip 1, `01:53:00Z`) — dense fog/haze + AE-drop comparison.
     - `seqD_clip2_01-59-00` (`f06000–f06054`, clip 2, `01:59:00Z`) — clip 2 sample sequence.
   - 60-tile full-timeline audit (`full_10min_60tile_timeline.png`, 1 frame every 10 s), 17 motion-peak frames, 10 top structural-diff frames, and 12 acoustic-peak frames.

## Face & Subject Detection Outcome

- **YuNet (1920×1080, 1 Hz, threshold 0.45):** Returned 14 detections across 600 frames. Zoomed visual inspection ([`yunet_hits_verification.png`](file:///home/antigravity/CCTV_FORENSIC_PROJECT/quality_analysis/yunet_hits_verification.png)) confirmed **100% false positives (pareidolia)** on static background features:
  - `(1873, 359)`: Right-wall bracket/shadow corner.
  - `(1686, 855)`: Concrete sidewalk crack.
  - `(1756, 285)`: Metal gate door lattice next to hanging lamp.
- **Full 10-Minute Visual & Audio Audit:** No human subject, vehicle, or authentic face was observed in `cam1` during `01:50:00Z – 02:00:00Z`. The primary scene change is warm/milky **fog, mist, or lens condensation** drifting across the lens starting at `~01:52:20Z` (`t ≈ 140 s`).

## Top 10 Highest-Quality Frames (Multi-Criteria Score)

Composite score: `0.30*z(lap_var) + 0.25*z(tenengrad) + 0.20*z(foliage_contrast) - 0.15*z(haze_dc) - 0.10*z(noise_sigma)`.

| Rank | File | Frame | Keyframe | Lap Var | Tenengrad | Noise σ | Blockiness | Foliage Std | Haze DC | Score |
| ---: | :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `cam1_01-50_01-55.dav` | **1900** | Yes | **476.32** | **7,973.60** | 1.0812 | 1.0931 | 20.60 | 55.0 | **1.8833** |
| 2 | `cam1_01-50_01-55.dav` | 2000 | Yes | 477.58 | 7,820.95 | 1.0768 | 1.0977 | 20.98 | 58.0 | 1.8683 |
| 3 | `cam1_01-50_01-55.dav` | 1950 | Yes | 456.50 | 7,687.85 | 1.0266 | 1.1033 | 20.11 | 54.0 | 1.7579 |
| 4 | `cam1_01-50_01-55.dav` | 2100 | Yes | 440.20 | 7,088.85 | 1.0454 | 1.0906 | 21.08 | 61.0 | 1.6052 |
| 5 | `cam1_01-50_01-55.dav` | 2050 | Yes | 427.12 | 7,039.60 | 0.9805 | 1.1047 | 20.75 | 59.0 | 1.5735 |
| 6 | `cam1_01-50_01-55.dav` | 1300 | Yes | 436.94 | 7,009.53 | 1.0257 | 1.0895 | 20.07 | 62.0 | 1.4917 |
| 7 | `cam1_01-50_01-55.dav` | 1700 | Yes | 436.28 | 7,078.75 | 1.0188 | 1.0862 | 19.82 | 62.0 | 1.4830 |
| 8 | `cam1_01-50_01-55.dav` | 1550 | Yes | 426.47 | 7,053.61 | 0.9842 | 1.0972 | 19.53 | 59.0 | 1.4646 |
| 9 | `cam1_01-50_01-55.dav` | 1750 | Yes | 419.47 | 6,883.51 | 0.9446 | 1.1023 | 19.11 | 59.0 | 1.3936 |
| 10 | `cam1_01-50_01-55.dav` | 50 | Yes | 397.60 | 6,738.27 | 0.9470 | 1.1008 | 20.18 | 59.0 | 1.3838 |

## Selected Regions of Interest (ROIs)

| ROI Name | Bounding Box `(x, y, w, h)` | Forensic Test Purpose |
| :--- | :--- | :--- |
| `gate_alcove` | `(1500, 140, 380, 360)` | Backlit brick wall glare, metal gate bars, dehazing & SR |
| `door_stoop_shoes` | `(1760, 420, 160, 220)` | Fine lattice door & footwear on concrete stoop |
| `gate_yunet_fp` | `(1690, 220, 160, 160)` | **Controlled hallucination audit** on YuNet false positive |
| `tree_camera` | `(460, 270, 120, 120)` | Small distant object (bullet camera mounted on tree) |
| `left_yard_chairs` | `(180, 740, 260, 280)` | Low-light shadow detail recovery (chairs/foliage) |
