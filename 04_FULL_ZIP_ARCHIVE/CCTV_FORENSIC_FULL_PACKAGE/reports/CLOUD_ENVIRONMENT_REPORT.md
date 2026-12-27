# Cloud Environment Report

**Inspection Timestamp:** 2026-12-26T21:59Z  
**Project Workspace:** `/home/antigravity/CCTV_FORENSIC_PROJECT`  
**Platform:** Google Antigravity Remote Agent VM (Ubuntu Linux, headless container/VM)

## Operating System & Hardware

| Property | Measured Value |
| :--- | :--- |
| OS | Ubuntu 24.04.5 LTS (Noble Numbat) |
| Kernel | Linux `6.18.65 #1-DevBox SMP PREEMPT_DYNAMIC x86_64` |
| CPU Architecture | `x86_64` |
| CPU Model | Intel(R) Xeon(R) CPU @ 2.30 GHz (KVM virtualized, AVX2/FMA/SSE4.2 supported) |
| Logical CPU Cores | 4 cores (1 socket, 4 cores, 1 thread/core) |
| L3 Cache | 45 MiB |
| RAM | 15 GiB total (15 GiB available at baseline) |
| Swap | 8.0 GiB total (0 B used at baseline) |
| Primary Filesystem (`/`) | 98 GiB total, 8.1 GiB used, **85 GiB available** (`overlay`) |
| Shared VirtioFS (`/.vm/virtiofs`) | 2.0 TiB total, 1.9 TiB available |
| GPU / VRAM / CUDA | **None detected** (no `nvidia-smi`, no `/dev/dri`, CPU-only execution) |

## Software & Permissions

| Component | Measured Value |
| :--- | :--- |
| Python (system/pyenv) | Python `3.12.16` (`/opt/pyenv/versions/3.12.16/bin/python3`) |
| Package Managers | `pip 26.3`, `uv` (`/opt/pipx/bin/uv`), `apt-get`, `npm 12.2.2` |
| User & Privileges | `antigravity` (uid 1001), passwordless `sudo` available for `apt-get` |
| Node.js | `v22.23.5` |
| Compilers / Build | `gcc 13.3.0`, `g++ 13.3.0`, `cmake 3.28.3`, `make 4.3` |
| Docker | `29.10.0` |
| Git | `2.56.1` |
| Network Access | Outbound HTTPS reachable (Google Drive API, Hugging Face, GitHub, PyPI, Ubuntu APT) |
| Persistent Storage | VM filesystem persists across conversation pauses for this conversation only |
| Multi-Agent Filesystem | Subagents inherit the same workspace (`inherit` mode); no branched/shared workspaces |
| Google Drive Plugin | Connected (`gdrive` CLI authenticated via injected token) |

## Forensic Implications of CPU-Only Execution

Because no NVIDIA/AMD GPU or OpenCL/Vulkan device is exposed in this VM:
1. Video decoding, HEVC packet inspection, optical flow, ECC alignment, denoising, deconvolution, and multi-frame fusion run efficiently on 4 AVX2-capable Xeon cores.
2. Deep learning restoration models are executed via **ONNX Runtime (`1.32.0`, CPUExecutionProvider)** rather than CUDA PyTorch, avoiding multi-gigabyte CUDA wheels and maximizing CPU throughput on cropped face ROIs rather than full 1080p frames.
