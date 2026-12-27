# Installation Report

**Reproducible Setup Script:** [`setup_environment.sh`](file:///home/antigravity/CCTV_FORENSIC_PROJECT/setup_environment.sh)  
**Pinned Requirements:** [`requirements.txt`](file:///home/antigravity/CCTV_FORENSIC_PROJECT/requirements.txt)  
**Virtual Environment:** `/home/antigravity/CCTV_FORENSIC_PROJECT/.venv` (Python `3.12.16`)

## System Tools Installed (`apt-get`)

| Tool | Version | Purpose |
| :--- | :--- | :--- |
| `ffmpeg` / `ffprobe` | `6.1.1-3ubuntu5` | Dahua `dhav` demuxing, HEVC decoding, packet/GOP/integrity inspection |
| `mediainfo` | `v24.01.1` | Independent container/stream verification (cross-check) |
| `exiftool` | `12.76` | Metadata inspection (confirmed `Unknown file type` for `DHAV`) |
| `file` | system default | File-type magic identification |
| `bc`, `p7zip-full` | system default | Arithmetic / archive utilities |

## Python Packages Installed (`uv pip`)

| Package | Version | Purpose |
| :--- | :--- | :--- |
| `opencv-python-headless` (+ `opencv-python` via `scenedetect[opencv]`) | `5.1.0.95` | Image processing, optical flow, ECC alignment, NLM, CLAHE, YuNet |
| `numpy` | `2.5.5` | Numerical array processing |
| `scipy` | `1.18.1` | Signal processing, FFT, Richardson-Lucy/Wiener deconvolution |
| `pillow` | `13.0.0` | Image I/O, annotations, contact sheets |
| `scikit-image` | `0.26.0` | SSIM, PSNR, restoration (`richardson_lucy`), morphology, filters |
| `pandas` | `3.1.2` | Frame metrics, packet manifests, statistical summaries |
| `matplotlib` | `3.11.2` | Motion timeline, quality distributions, comparison plots |
| `av` (PyAV) | `19.1.0` | Fast direct FFmpeg-backed decoding of DHAV/HEVC streams |
| `scenedetect` | `0.7.4` | Scene/event segmentation support |
| `onnxruntime` | `1.32.0` | CPU inference engine for face detection and AI restoration models |
| `imageio` / `imageio-ffmpeg` | `2.39.0` / `0.8.2` | Additional media I/O |
| `imutils`, `tqdm`, `tabulate` | `0.5.4` / `4.70.2` / `0.10.0` | Utility helpers |

> **Note:** `scenedetect[opencv]` pulled in `opencv-python==5.1.0.95` alongside `opencv-python-headless==5.1.0.95`. Both resolve cleanly on headless Linux without display errors when using non-GUI APIs.

## Project Reusable Skill Files

Project-specific skill instruction files were created in [`.agents/skills/`](file:///home/antigravity/CCTV_FORENSIC_PROJECT/.agents/skills):
- `cctv-forensic-analysis/SKILL.md`
- `hevc-video-engineering/SKILL.md`
- `frame-extraction-selection/SKILL.md`
- `image-quality-assessment/SKILL.md`
- `image-deblurring/SKILL.md`
- `multiframe-reconstruction/SKILL.md`
- `face-region-restoration/SKILL.md`
- `multicamera-sync/SKILL.md`
- `forensic-validation/SKILL.md`

*(Note: These are reusable local Markdown skill instruction files inside the project directory, not platform-global built-in plugins.)*
