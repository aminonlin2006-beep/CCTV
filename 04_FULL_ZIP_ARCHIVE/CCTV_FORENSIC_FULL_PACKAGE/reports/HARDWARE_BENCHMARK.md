# Hardware Benchmark Report

**Benchmark Script Output:** [`logs/benchmark.json`](file:///home/antigravity/CCTV_FORENSIC_PROJECT/logs/benchmark.json)  
**Environment:** 4-core Intel Xeon @ 2.30 GHz (AVX2), 15 GiB RAM, Ubuntu 24.04.5 LTS, Python 3.12.16, OpenCV 5.1.0 (`cv2_threads = 4`).

## Measured Performance

| Workload | Input Size | Measured Latency / Throughput | Notes |
| :--- | :--- | :--- | :--- |
| NumPy FP32 Matrix Multiply | 1024 × 1024 | **26.69 ms** | BLAS-backed single call |
| OpenCV Laplacian Variance | 1920 × 1080 (gray) | **59.81 ms / frame** (~16.7 fps) | Full-frame sharpness metric |
| Farneback Dense Optical Flow | 960 × 540 (gray) | **342.58 ms / pair** (~2.9 pairs/s) | Half-res motion estimation |
| Non-Local Means (`fastNlMeansDenoisingColored`) | 256 × 256 (BGR) | **279.94 ms / crop** | Suitable for selected ROIs, not full 15k frames |
| SSIM + PSNR (`skimage.metrics`) | 256 × 256 (BGR) | **77.74 ms / pair** | Validation comparison cost |
| Sequential Disk Write (fsync) | 100 MiB | **0.866 s (115.4 MiB/s)** | Overlay FS |
| Sequential Disk Read | 100 MiB | **0.119 s (843.0 MiB/s)** | Page-cache warm |

## OpenCV 5.1.0 Capability Verification

| Feature | Available |
| :--- | :--- |
| `calcOpticalFlowFarneback` | Yes |
| `findTransformECC` | Yes |
| `fastNlMeansDenoisingColored` | Yes |
| `FaceDetectorYN` (YuNet) | Yes |
| `CascadeClassifier` | **No** (removed/relocated in OpenCV 5.1.0 — replaced by YuNet & SCRFD ONNX) |

## Resource Planning

- Full 15,000-frame motion scan uses downscaled 320×180 grayscale diffs in PyAV (multi-threaded decoding) so it completes in well under 2 minutes without filling disk with 15,000 lossless 1080p PNGs.
- Heavy restoration (NLM, Richardson-Lucy, ECC multi-frame SR, ONNX face models) is targeted strictly at cropped face/subject ROIs and top-ranked candidate frames around detected motion events.
