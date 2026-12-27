# Independent Forensic Validation Report

**Validation Metrics CSV:** [`comparisons/validation_metrics.csv`](file:///home/antigravity/CCTV_FORENSIC_PROJECT/comparisons/validation_metrics.csv)  
**Inter-Model Divergence JSON:** [`comparisons/inter_model_divergence.json`](file:///home/antigravity/CCTV_FORENSIC_PROJECT/comparisons/inter_model_divergence.json)  
**Master Visual Sheet:** [`final_deliverables/FINAL_VISUAL_COMPARISON_CONTACT_SHEET.png`](file:///home/antigravity/CCTV_FORENSIC_PROJECT/final_deliverables/FINAL_VISUAL_COMPARISON_CONTACT_SHEET.png)

## Ground-Truth Disclaimer

> [!IMPORTANT]
> **No uncompressed master recording or ground-truth reference photograph exists for this scene.**  
> Consequently, SSIM, PSNR, RMSE, and edge correlation reported below measure **fidelity and divergence relative to the compressed source frame (`f01900`)**, **NOT** absolute reconstruction accuracy against physical reality. Higher sharpness (`lap_proc`) or prettier visual appearance **never** proves that newly introduced detail is authentic.

## Cross-Method Quantitative Comparison (Downsampled to Native ROI Grid)

### `gate_alcove` (Backlit Metal Gate & Brick Wall)

| Method | Category | SSIM vs Orig | PSNR (dB) | RMSE | Edge Corr | Sharpness Ratio |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| `mf_02_trimmed_mean_15f` | `[B]` Multi-Frame | **0.9896** | **41.27** | **2.20** | **0.9982** | 0.958 |
| `mf_01_temporal_median_15f` | `[B]` Multi-Frame | 0.9885 | 40.85 | 2.31 | 0.9980 | 0.957 |
| `mf_04_shift_and_add_2x_rl` | `[B]` Multi-Frame | 0.9870 | 39.66 | 2.65 | 0.9976 | 0.838 |
| `ai_span_kendata_x4` | `[C]` AI-Est | 0.9792 | 30.77 | 7.38 | 0.9928 | 1.260 |
| `cons_01_dehazed_dcp` | `[B]` Signal | 0.9689 | 25.37 | 13.74 | 0.9907 | 1.312 |
| `cons_03_denoised_nlm` | `[B]` Signal | 0.9560 | 25.19 | 14.02 | 0.9899 | 1.252 |
| `ai_real_esrgan_x2` | `[C]` AI-Est | 0.8837 | 26.41 | 12.19 | 0.9195 | **0.479** *(smoothed)* |
| `cons_06_conservative_final` | `[B]` Signal | 0.8218 | 17.03 | 35.90 | 0.9395 | **2.770** *(contrast push)* |

### `door_stoop_shoes` & `tree_camera` Highlights

- **Multi-Frame Trimmed Mean** achieved the highest fidelity on **every single ROI**:
  - `door_stoop_shoes`: `SSIM = 0.9912`, `PSNR = 42.78 dB`, `edge_corr = 0.9983`
  - `tree_camera`: `SSIM = 0.9813`, `PSNR = 41.70 dB`, `edge_corr = 0.9902`
  - `left_yard_chairs`: `SSIM = 0.9839`, `PSNR = 41.73 dB`, `edge_corr = 0.9943`
- **Conservative Stage 6 (`CLAHE + RL + USM`)** dramatically raised contrast/edge energy (`sharpness_ratio = 2.63× – 8.80×`), which aids visual inspection of dark zones (`left_yard_chairs`, `tree_camera`) but noticeably shifts luminance/RMSE (`19.6–39.0`) relative to the original sensor levels. Stage 1–3 outputs preserve original tonal balance far more closely (`SSIM = 0.91–0.98`).

### Controlled Face-Model Inter-Model Divergence (`gate_yunet_fp`, 512×512)

| Model Pair | SSIM | PSNR (dB) | RMSE | Edge Corr |
| :--- | ---: | ---: | ---: | ---: |
| `codeformer_w0.5` vs `codeformer_w0.9` | 0.8156 | 23.23 | 17.59 | 0.7856 |
| `gfpgan_1.4` vs `codeformer_w0.9` | 0.7210 | 15.21 | 44.26 | 0.7336 |
| `gfpgan_1.4` vs `codeformer_w0.5` | 0.6457 | 14.21 | 49.68 | 0.5959 |
| `gfpgan_1.4` vs `restoreformer_pp` | 0.6370 | 15.29 | 43.87 | 0.5870 |
| `codeformer_w0.9` vs `restoreformer_pp` | 0.6107 | 15.33 | 43.66 | 0.5609 |
| **`codeformer_w0.5` vs `restoreformer_pp`** | **0.5673** | **14.34** | **48.93** | **0.4900** |

**Forensic Conclusion:** Independent generative models disagree dramatically on edge structure (**`edge_corr = 0.49 – 0.73`** across architectures) and diverge severely from source pixels (`PSNR 13.9–16.5 dB` for CodeFormer/RestoreFormer++). Such disagreement is direct quantitative evidence of **model-prior hallucination** rather than recovery of latent original signal.

## Independent Method Assessment Summary

| Question | Verified Answer |
| :--- | :--- |
| Best faithful baseline for evidence viewing? | **Multi-Frame Trimmed Mean (15f)** + gentle **DCP dehazing** (for foggy frames) |
| Does 2× multi-frame SR recover new detail above 1080p Nyquist? | **No** — static camera (`≤0.034 px` shift) provides noise reduction only |
| Are AI face models reliable on this footage? | **No** — zero genuine faces present; strong hallucination on false-positive gate crops |
| Are original files unaltered? | **Yes** — `chmod 444`, SHA-256 unchanged |
