# Experimental AI Restoration Report

> [!WARNING]
> **ALL AI OUTPUTS IN THIS REPORT ARE STRICTLY CLASSIFIED AS:**  
> **`AI-ESTIMATED / NOT VERIFIED ORIGINAL DETAIL`**  
> They are stored separately in [`experimental_ai_restoration/`](file:///home/antigravity/CCTV_FORENSIC_PROJECT/experimental_ai_restoration) with red warning banners stamped onto presentation files and must **never** replace original/conservative outputs or be treated as authoritative identification evidence.

**Provenance Log:** [`experimental_ai_restoration/ai_provenance_log.json`](file:///home/antigravity/CCTV_FORENSIC_PROJECT/experimental_ai_restoration/ai_provenance_log.json)  
**Hallucination Audit Sheet:** [`final_deliverables/AI_FACE_HALLUCINATION_AUDIT.png`](file:///home/antigravity/CCTV_FORENSIC_PROJECT/final_deliverables/AI_FACE_HALLUCINATION_AUDIT.png)

## Models Executed (ONNX Runtime 1.32.0, CPUExecutionProvider, 4 Threads)

| Model | SHA-256 (prefix) | ROIs Tested | Input Source | Params | Runtime (s) | Hallucination / Artifact Risk |
| :--- | :--- | :--- | :--- | :--- | ---: | :--- |
| `span_kendata_x4.onnx` | `7478c40953...` | All 5 ROIs | `mf_median(f1900–f1914)` | `scale=4` | 0.15 – 1.49 s | Moderate: synthesizes crisp 4× edges along quantized blocks |
| `real_esrgan_x2.onnx` | `5be2d62ab3...` | All 5 ROIs | `mf_median(f1900–f1914)` (even dims, ≤240 px) | `scale=2` | 0.76 – 2.94 s | High on fine CCTV textures: oil-paint smoothing removes real mortar/lattice lines |
| `gfpgan_1.4.onnx` | `accc4757b2...` | `gate_yunet_fp` | `mf_median` (512×512 `[-1,1]`) | default | 2.95 s | **SEVERE:** StyleGAN portrait prior applied to non-face metal gate |
| `codeformer.onnx` | `21710e7ab6...` | `gate_yunet_fp` | `mf_median` (512×512 `[-1,1]`) | `w=0.5`, `w=0.9` | 6.91 – 7.23 s | **SEVERE:** Synthesizes cyan/brown color shifts & spurious face-like tones |
| `restoreformer_plus_plus.onnx` | `164818b70d...` | `gate_yunet_fp` | `mf_median` (512×512 `[-1,1]`) | default | 8.44 s | **SEVERE:** Invents dark-blue high-contrast outlines (`sharpness_ratio=1.97`) |

## Observed Failure Modes (Evidence from This Project)

1. **Real-ESRGAN x2 Over-Smoothing ("Painterly" Texture Loss):**  
   On `gate_alcove` and `tree_camera`, Real-ESRGAN x2 visibly turned fine brick mortar, gate lattice bars, and background foliage into flat, brushed patches—dropping Pearson edge correlation from **`0.998`** (multi-frame) down to **`0.9195`** (`gate_alcove`) and **`0.9155`** (`tree_camera`).
2. **SPAN-Kendata x4 Fidelity vs Synthesis:**  
   SPAN x4 stayed markedly closer to the input structure (`SSIM = 0.973–0.982`, `edge_corr = 0.985–0.993`), making it less destructive than Real-ESRGAN x2 on structural scenes, though 4× micro-edge sharpness still represents neural interpolation rather than verified optical detail.
3. **Controlled Blind Face-Restoration Audit (`gate_yunet_fp`):**  
   Because `cam1` contained **no authentic faces**, all three blind face-restoration models were evaluated on `gate_yunet_fp`—the metal gate lattice where YuNet produced false-positive detections—to test robustness:
   - **`CodeFormer (w=0.5)`** drastically distorted both color and structure (**`SSIM = 0.5684`**, **`PSNR = 13.88 dB`**, **`RMSE = 51.61`**, **`edge_corr = 0.8055`**).
   - **`RestoreFormer++`** invented harsh synthetic contours (**`SSIM = 0.6970`**, **`RMSE = 38.07`**, **`sharpness_ratio = 1.970`**).
   - **`GFPGAN v1.4`** stayed closer pixel-wise (`SSIM = 0.8958`, `RMSE = 13.12`) but still applied facial-prior smoothing/sharpening to iron bars.
   - This quantifies failure on this specific false-positive gate crop. It does **not** establish how these models perform on a genuine face crop, nor justify a blanket rejection of face-restoration models.


---

## Methodological clarification (2026-12-28)

The table and false-positive audit above concern the metal-gate detection test. They must not be read as a complete evaluation of the models on CAM3 face imagery. The repository's separate `scripts/12_restore_cam3_suspect_face.py` also invokes SPAN, Real-ESRGAN, GFPGAN, CodeFormer (multiple weights), and RestoreFormer++ on two multi-frame CAM3 suspect crops (`subwinA_f535` and `subwinB_f542`). Those real-crop experiments are relevant and must be assessed from their own saved outputs, provenance log, and per-method metrics. The gate false-positive results cannot substitute for that assessment.

The script's former directional Richardson–Lucy step used head displacement between adjacent frames to construct an exposure-blur PSF. That is not physically justified by inter-frame velocity alone. The script has therefore been corrected to skip that directional deblur unless an independently supported exposure-time PSF is available. The isotropic Gaussian-PSF result remains a separately labeled experiment, not a measured camera PSF.

No family of restoration models is prohibited by this report. Conclusions must be limited to the tested inputs, model versions, settings, and observed artifacts.
