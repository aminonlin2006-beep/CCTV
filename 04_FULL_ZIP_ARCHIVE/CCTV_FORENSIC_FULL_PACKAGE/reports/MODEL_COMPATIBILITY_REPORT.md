# Model Compatibility Report

**Hardware Target:** 4-core Intel Xeon @ 2.30 GHz (AVX2), 15 GiB RAM, **CPU-only** (no GPU/CUDA/Vulkan)  
**Inference Engine:** ONNX Runtime `1.32.0` (`CPUExecutionProvider`)

## Evaluated Models Matrix

| Model | Role | Format / Source | Size | Status | Notes |
| :--- | :--- | :--- | ---: | :--- | :--- |
| **YuNet (`face_detection_yunet_2023mar.onnx`)** | Face & 5-landmark detection | ONNX (`opencv_zoo`, MIT) | 0.23 MB | **Installed & Verified** | Native OpenCV 5.1.0 `FaceDetectorYN` |
| **SCRFD-2.5G (`scrfd_2.5g.onnx`)** | Small/low-res CCTV face detection | ONNX (`facefusion/models-3.0.0`, non-comm research) | 3.30 MB | **Installed & Verified** | Dynamic resolution, 5-point landmarks |
| **SPAN-Kendata x4 (`span_kendata_x4.onnx`)** | Fast 4× super-resolution | ONNX (`facefusion/models-3.0.0`, Apache-2.0) | 1.72 MB | **Installed & Verified** | Ultra-fast CPU SR baseline |
| **Real-ESRGAN x2 (`real_esrgan_x2.onnx`)** | General 2× super-resolution / denoising | ONNX (`facefusion/models-3.0.0`, BSD-3) | 69.55 MB | **Installed & Verified** | Practical on cropped ROIs on CPU |
| **GFPGAN v1.4 (`gfpgan_1.4.onnx`)** | Generative blind face restoration | ONNX (`facefusion/models-3.0.0`, Apache-2.0) | 340.30 MB | **Installed & Verified** | **AI-ESTIMATED ONLY** — strong StyleGAN prior |
| **CodeFormer (`codeformer.onnx`)** | Codebook-based face restoration | ONNX (`facefusion/models-3.0.0`, NTU S-Lab) | 376.95 MB | **Installed & Verified** | Tunable fidelity weight `w` (`double` scalar input) |
| **RestoreFormer++ (`restoreformer_plus_plus.onnx`)** | Dictionary/transformer face restoration | ONNX (`facefusion/models-3.0.0`, Apache-2.0) | 294.26 MB | **Installed & Verified** | Independent architecture for divergence check |
| **Restormer** | Deblurring / denoising transformer | PyTorch | >100 MB + PyTorch | Not Installed | Heavy full-res attention; impractical on 4 CPU cores without GPU |
| **MPRNet** | Multi-stage deblurring | PyTorch | >80 MB + PyTorch | Not Installed | CPU runtime prohibitive; replaced by classical RL/Wiener deconvolution |
| **BasicVSR++** | Recurrent video super-resolution | PyTorch / MMagic | >300 MB + CUDA | Not Installed | Requires CUDA/large VRAM; replaced by ECC multi-frame SR |
| **EDVR** | Deformable alignment VSR | PyTorch / BasicSR | >200 MB + CUDA | Not Installed | Requires CUDA; replaced by optical flow / ECC fusion |

## SHA-256 Checksums of Downloaded Models

```
2c07342347cef21a619c49dd5664fb8c09570ae9eda5bff3e385c11eafc45ada  scrfd_2.5g.onnx
7478c40953a5902efd785ef1fe8e07a8bb7e7ee9b1977273550813ceefae6348  span_kendata_x4.onnx
5be2d62ab3b0357986efb20a19638334c0e7a2a055ccbc52c77063da0482b3bb  real_esrgan_x2.onnx
accc4757b26bdb89b32b4d3500d4f79c9dff97c1dd7c7104bf9dcb95e3311385  gfpgan_1.4.onnx
21710e7ab61c82683576c428e9c1b6fe1ed419586b7b39e394c3449c294b550f  codeformer.onnx
164818b70d1745da4108a45c9263b05452236d14ac0ffab2202af0ac4a438195  restoreformer_plus_plus.onnx
```

## Forensic Caution on Generative Face Models

GFPGAN v1.4, CodeFormer, and RestoreFormer++ contain learned facial priors trained on high-resolution portrait datasets (FFHQ). When given a heavily compressed/low-resolution CCTV crop, they synthesize plausible eyes, noses, mouths, skin pores, and hairlines that **do not exist in the original bitstream**. All outputs from these models are segregated into `experimental_ai_restoration/` and visibly stamped `AI-ESTIMATED / NOT VERIFIED ORIGINAL DETAIL`.
