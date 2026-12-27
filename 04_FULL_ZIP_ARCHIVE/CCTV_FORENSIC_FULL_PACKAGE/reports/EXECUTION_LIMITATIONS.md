# Execution Limitations Report

## Environment & Hardware Limitations

1. **No GPU / Hardware Acceleration:** The remote VM exposes no NVIDIA GPU, CUDA runtime, `/dev/dri`, or Vulkan hardware encoder/decoder. Consequently:
   - Heavy video-transformer/recurrent VSR models (**BasicVSR++**, **EDVR**, **Restormer**, **MPRNet**) are impractical for full 1080p sequences on 4 CPU cores.
   - AI face restoration (**GFPGAN v1.4**, **CodeFormer**, **RestoreFormer++**) and super-resolution (**Real-ESRGAN x2**, **SPAN x4**) are executed on **CPU via ONNX Runtime 1.32.0** strictly on cropped face/region-of-interest patches and top candidate frames.
2. **Maximum Execution Duration / Memory:** While the VM persists across pauses, individual long commands should stay bounded and checkpointed to disk (CSV/JSON manifests + stage outputs) so no computation is lost.
3. **Subagent Filesystem Mode:** Subagents execute sequentially/concurrently inside the same workspace (`inherit` mode) without isolated git branches; directory ownership must be partitioned cleanly.
4. **Google Drive Scope:** The user explicitly linked **two** files (`cam1_01-50_01-55.dav` and `cam1_01-55_02-00.dav`). Although the parent Drive folder (`1h2UCySBaoloog97YiHYhvHkjZUW3AFgS`) was found to contain **56 `.dav` files across `cam1`–`cam8` (01:40–02:14)**, only the two user-specified `cam1` files were downloaded and forensically processed to respect scope and avoid unauthorized bulk downloads. Cross-camera analysis against `cam2`–`cam8` can be added immediately if the user requests those segments.

## Tooling & Format Limitations

1. **ExifTool:** Reports `Unknown file type` for Dahua `.dav` (`DHAV`) containers.
2. **MediaInfo v24.01:** Misidentifies the `.dav` file as raw `HEVC` (failing to parse the proprietary `DHAV` wrapper, audio stream, FPS, and timestamps). `ffprobe`/`ffmpeg` (`dhav` demuxer) is required for accurate metadata extraction.
3. **OpenCV 5.1.0:** `cv2.CascadeClassifier` is unavailable in this build; face detection uses ONNX **YuNet** (`face_detection_yunet_2023mar.onnx`) and **SCRFD 2.5G** (`scrfd_2.5g.onnx`).
4. **No Ground Truth:** No high-resolution reference photo or uncompressed master exists for the recorded scene. Therefore, no objective accuracy claim can be made for hallucinated/synthesized facial details produced by generative AI models.

## Forensic Source Data Limitations

1. **Extreme HEVC Compression (~0.020 bpp):** Both `cam1` clips are CBR **~1,048 kbps** at 1920×1080p25 (`yuv420p`, 8-bit). At 1.05 Mbps for 2 MP video, HEVC quantization heavily attenuates fine texture, facial skin detail, and low-contrast edges.
2. **DHAV Timestamp Jitter:** Dahua's DHAV muxer produces integer-second wall-clock synchronization jumps (23 non-monotonic DTS warnings per file, PTS deltas ranging from `-320 ms` to `+400 ms`), requiring frame-index ordering rather than raw PTS for uniform temporal processing.
