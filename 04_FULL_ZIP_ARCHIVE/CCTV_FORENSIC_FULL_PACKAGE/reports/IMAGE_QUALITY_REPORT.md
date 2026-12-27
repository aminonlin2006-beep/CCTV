# Image Quality Assessment Report

**Analysis Plots:** [`quality_analysis/image_quality_and_gop_analysis.png`](file:///home/antigravity/CCTV_FORENSIC_PROJECT/quality_analysis/image_quality_and_gop_analysis.png) | [`quality_analysis/motion_timeline.png`](file:///home/antigravity/CCTV_FORENSIC_PROJECT/quality_analysis/motion_timeline.png)  
**Source Data:** [`quality_analysis/frame_quality_ranking.csv`](file:///home/antigravity/CCTV_FORENSIC_PROJECT/quality_analysis/frame_quality_ranking.csv)

## Scene Illumination & Color Characteristics

- **Mode:** Color night recording (**NOT** IR monochrome) — mean inter-channel difference `|R-G|+|G-B| / 2 = 8.123`.
- **Overall Luminance:** Mean `107.05 / 255`, std `43.00 / 255`.
- **Dynamic Range Challenge:** Extreme highlight clipping inside the right-hand gate alcove (`>= 250`) due to an unshielded overhead floodlight, paired with low-contrast shadowed foliage in the lower left yard.
- **Duplicate Frames:** **0 exact duplicates** across all 15,000 decoded frames (80 near-static frames with MAD < 0.15 in clip 1; 21 in clip 2).

## Environmental Degradation Transition (~01:52:20Z)

| Regime | Time Window | I-Frame Laplacian Var | Foliage Std | Dark-Channel Haze Median |
| :--- | :--- | ---: | ---: | ---: |
| **Clear Baseline** | `01:50:00Z – 01:52:18Z` (`t = 0–138 s`) | **~350 – 478** | **19 – 21** | **54 – 67** |
| **Dense Fog/Mist/Condensation** | `01:52:20Z – 02:00:00Z` (`t = 140–600 s`) | **~110 – 290** | **11 – 15** | **82 – 110** |

The worst recorded keyframes reach **Laplacian variance `109.57`** (clip 2 `f00450`) and **dark-channel median `97.0`** (clip 1 `f03600`) — representing a **~4× drop in effective edge sharpness** compared to `f01900–f02000`.

## HEVC GOP Pumping & Blockiness Artifact

Across the clear baseline sequence `seqA` (`cam1_01-50_01-55.dav`, frames `0–59`):
- **Sharpness builds steadily across the 50-frame GOP** (`f0`: `297` → `f50` I-frame: **`397.6`**), then drops immediately at `f51` (`390.0`).
- **Average I-frame vs P-frame metrics in `seqA`:**

| Metric | P-Frames (`is_keyframe=False`) | I-Frames (`is_keyframe=True`, `f0` & `f50`) | Interpretation |
| :--- | ---: | ---: | :--- |
| Laplacian Variance | 348.06 | 347.38 | `f0` is cold-start (`297`); `f50` peaks (`397.6`) |
| Tenengrad Gradient Energy | 6,140.66 | 6,078.20 | Gradual P-frame residual refinement |
| Noise Sigma (Immerkaer) | 0.9573 | **0.9064** | I-frames slightly cleaner than P-frames |
| 8-px Blockiness Index | **1.0556** | 1.0854 | Slightly stronger 8-px block boundary contrast on I-frames |
| FFT HF Ratio | 0.8011 | 0.8006 | Comparable high-frequency energy share |

*(Note: Quantitative quality scores guide candidate selection only; a higher score does not establish evidentiary authenticity or identity.)*

## Audio Stream Forensics (`pcm_alaw`, 8 kHz Mono)

| Clip | Global RMS | Median 1s RMS | Max 1s RMS | Loudest Relative Seconds |
| :--- | ---: | ---: | ---: | :--- |
| `cam1_01-50_01-55.dav` | 111.59 | 88.74 | **421.89** | `243 s` (01:54:03), `234 s`, `237 s`, `235 s`, `212 s` |
| `cam1_01-55_02-00.dav` | 126.02 | 106.31 | **442.45** | `40 s` (01:55:40), `71 s`, `103 s`, `70 s`, `102 s` |

Visual inspection of extracted frames at all 12 acoustic-peak seconds (`audio_peak_frames_sheet.png`) confirmed no visible person or vehicle entering the `cam1` FOV at those moments; the acoustic peaks appear to originate off-camera (or from wind/environmental noise).
