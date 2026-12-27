# Restoration Methods Report (Conservative & Multi-Frame)

**Outputs:** [`conservative_restoration/`](file:///home/antigravity/CCTV_FORENSIC_PROJECT/conservative_restoration) | [`multi_frame_restoration/`](file:///home/antigravity/CCTV_FORENSIC_PROJECT/multi_frame_restoration)  
**Pipeline Script:** [`scripts/07_restoration_and_validation_pipeline.py`](file:///home/antigravity/CCTV_FORENSIC_PROJECT/scripts/07_restoration_and_validation_pipeline.py)  
**Visual Comparison:** [`comparisons/full_frame_dehaze_comparison.png`](file:///home/antigravity/CCTV_FORENSIC_PROJECT/comparisons/full_frame_dehaze_comparison.png)

## 1. Conservative Signal-Processing Pipeline

Every processing stage was saved separately per ROI with zero AI generation, exact aspect ratio preservation, and original crops retained:

| Stage | File | Method & Parameters | Purpose |
| :--- | :--- | :--- | :--- |
| 0 | `00_original.png` | Lossless PNG crop from `f01900` (or `f04500`) | Unmodified baseline `[A]` |
| 1 | `01_dehazed_dcp.png` | Dark Channel Prior (`omega=0.55` clear / `0.78` hazy, `t0=0.20–0.28`, Gaussian transmission smoothing) | Suppress milky atmospheric fog/condensation veil `[B]` |
| 2 | `02_deblocked_bilateral.png` | Bilateral filter (`d=5, sigmaColor=18, sigmaSpace=18`) | Mild edge-preserving HEVC block softening |
| 3 | `03_denoised_nlm.png` | `fastNlMeansDenoisingColored` (`h=4, template=7, search=15`) | Suppress residual chroma/luma noise |
| 4 | `04_clahe_lab.png` | LAB `CLAHE` (`clipLimit=1.8, tileGrid=(4,4)`) | Adaptive local contrast in foliage & shadows |
| 5 | `05_richardson_lucy_blend.png` | Gaussian PSF (`5×5, σ=0.8`), 6 iters, 50/50 blend with stage 4 | Mild deconvolution without ringing |
| 6 | `06_conservative_final_lanczos2x.png` | Unsharp mask (`1.25 / -0.25, σ=1.0`) + Lanczos-4 `2×` upscale | Viewing clarity only; no invented features |

### Full-Frame Dehazing Result (`f04500`, Heavy Haze at `01:53:00Z`)
- Dark Channel Prior dehazing substantially attenuated the dense milky fog veil across tree bark, bushes, concrete cracks, and the gate alcove without synthesizing geometry.
- **Physical Limit Observed:** Pixels clipped to pure white (`255`) by the unshielded overhead alcove floodlight cannot be recovered by dehazing or contrast stretching because the sensor saturated prior to encoding.

## 2. Multi-Frame Reconstruction (`best_f1900`: `f1900–f1914`; `hazy_f4500`: `f4500–f4514`)

15 consecutive frames per ROI were registered using sub-pixel **ECC (`cv2.findTransformECC`, `MOTION_TRANSLATION`)** with outlier rejection (`corr_thresh = 0.90` clear / `0.80` hazy, `|shift| < 8 px`).

| ROI Sequence | Accepted / Total | Noise σ (1-frame) | Noise σ (Median) | Noise σ (Trimmed Mean) | Max Sub-Pixel Shift `(dx, dy)` |
| :--- | :---: | ---: | ---: | ---: | :--- |
| `best_f1900_gate_alcove` | 15 / 15 | 1.856 | 1.775 (−4.4%) | **1.746 (−5.9%)** | `(0.002, 0.004) px` |
| `best_f1900_door_stoop_shoes` | 15 / 15 | 1.542 | 1.466 (−4.9%) | **1.419 (−8.0%)** | `(0.007, 0.005) px` |
| `best_f1900_tree_camera` | 15 / 15 | 0.875 | 0.839 (−4.2%) | **0.787 (−10.1%)** | `(0.018, 0.034) px` |
| `best_f1900_left_yard_chairs` | 15 / 15 | 0.792 | 0.803 (+1.5%*) | **0.758 (−4.3%)** | `(0.004, 0.008) px` |
| `best_f1900_gate_yunet_fp` | 15 / 15 | 3.411 | 3.297 (−3.3%) | **3.243 (−4.9%)** | `(0.005, 0.004) px` |
| `hazy_f4500_gate_alcove` | 15 / 15 | 1.393 | 1.462 (+4.9%*) | **1.350 (−3.1%)** | `(0.005, 0.007) px` |

*\*Immerkaer's Laplacian-based estimator can rise slightly on temporal median outputs where fine foliage/brick textures become less blurred by transient noise/compression fluctuations; trimmed-mean fusion reduced estimated noise across all 6 sequences.*

### Key Scientific Finding on Super-Resolution
Because `cam1` is rigidly mounted (**max shift `0.002–0.034 px`** — far below the ~0.25–0.5 px sub-pixel jitter needed for alias-canceling multi-frame super-resolution) and HEVC P-frames reuse quantized residuals from the same stationary background, **multi-frame fusion excels at noise suppression and temporal stability** (`SSIM = 0.978–0.991`, `PSNR = 38.2–42.8 dB`), **not genuine sub-pixel resolution gain**.
