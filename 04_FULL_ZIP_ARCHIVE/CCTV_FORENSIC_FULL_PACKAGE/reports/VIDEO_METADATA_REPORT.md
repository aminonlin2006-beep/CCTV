# Video Metadata & Container Forensic Report

**Manifest:** [`originals/FILE_MANIFEST.csv`](file:///home/antigravity/CCTV_FORENSIC_PROJECT/originals/FILE_MANIFEST.csv)  
**Detailed Telemetry:** [`metadata/video_stream_forensics.json`](file:///home/antigravity/CCTV_FORENSIC_PROJECT/metadata/video_stream_forensics.json)  
**Source Protection:** Originals stored in `originals/` with `chmod 444` (read-only).

## Evidence Inventory & Checksums

| Filename | Size (bytes) | Size (MiB) | SHA-256 | Magic Bytes |
| :--- | ---: | ---: | :--- | :--- |
| `cam1_01-50_01-55.dav` | 42,395,714 | 40.43 | `772c96dcae2b3795c35758b49289bf28d8527dd232c83feee2bc1b8bde6d4a04` | `44 48 41 56` (`DHAV`) |
| `cam1_01-55_02-00.dav` | 42,406,916 | 40.44 | `b7926a73e3358f43982596dcba172f07c391a8e51485d764ef5faa2ca92100af` | `44 48 41 56` (`DHAV`) |

## Container & Tool Discrepancy Analysis

- **Actual Format:** Proprietary **Dahua `DHAV`** DVR container (NOT a raw `.265` / HEVC elementary stream). Header bytes begin with ASCII `DHAV` (`44 48 41 56`), wrapping embedded HEVC Annex-B NAL units (`VPS=32`, `SPS=33`, `PPS=34`, `IDR_W_RADL=19`, `TRAIL_R=1`) and G.711 A-law audio packets.
- **`file`:** Reports generic `data`.
- **`exiftool 12.76`:** Reports `Error: Unknown file type`.
- **`mediainfo v24.01`:** Misidentifies as raw `HEVC` (`FileExtension_Invalid: hevc h265 265`) and omits audio, duration, frame rate, and timestamps.
- **`ffprobe 6.1.1` (`dhav` demuxer):** Accurately parses both video and audio streams, exact durations, epoch timestamps, and packet structures.

## Stream Specifications (Verified)

| Parameter | `cam1_01-50_01-55.dav` | `cam1_01-55_02-00.dav` | User Preliminary Estimate |
| :--- | :--- | :--- | :--- |
| Video Codec | **H.265 / HEVC** (`Main@L4.1`, level 123) | **H.265 / HEVC** (`Main@L4.1`, level 123) | H.265 / HEVC |
| Display Resolution | **1920 × 1080** (16:9, ~2.07 MP) | **1920 × 1080** (16:9, ~2.07 MP) | ~2 MP |
| Coded Resolution | 1920 × 1088 (8 px bottom crop pad) | 1920 × 1088 (8 px bottom crop pad) | — |
| Pixel Format / Range | `yuv420p`, 8-bit, TV range (`16–235`) | `yuv420p`, 8-bit, TV range (`16–235`) | — |
| Frame Rate (Declared / Actual) | `25/1` / **24.9900 fps** | `25/1` / **24.9967 fps** | ~25 fps |
| Duration | **300.00 s** (PTS span 300.08 s) | **300.00 s** (PTS span 300.00 s) | ~5 min |
| Total Video Frames | **7,500** | **7,500** | — |
| Start Time (Epoch / UTC) | `1797990600` (`2026-12-23T01:50:00Z`) | `1797990900` (`2026-12-23T01:55:00Z`) | — |
| Overall Bitrate | **1,130.55 kbps** | **1,130.85 kbps** | — |
| Video Bitrate (avg) | **1,048.32 kbps** (~0.0202 bpp) | **1,048.54 kbps** (~0.0202 bpp) | — |
| Audio Stream | `pcm_alaw` (G.711 A-law), 8 kHz, mono, 64 kbps (3,750 pkts) | `pcm_alaw` (G.711 A-law), 8 kHz, mono, 64 kbps (3,750 pkts) | — |

## GOP, Frame Types & Bitrate Behavior

| Metric | `cam1_01-50_01-55.dav` | `cam1_01-55_02-00.dav` |
| :--- | ---: | ---: |
| I-Frames (`IDR_W_RADL`, keyframe) | 150 | 150 |
| P-Frames (`TRAIL_R`) | 7,350 | 7,350 |
| B-Frames | **0** (`has_b_frames=0`) | **0** (`has_b_frames=0`) |
| GOP Length (exact / unique) | **50 frames (2.0 s fixed)** | **50 frames (2.0 s fixed)** |
| I-Frame Size (mean / min / max) | 56,706 B / 15,825 B / 100,088 B | 45,810 B / 14,905 B / 79,224 B |
| P-Frame Size (mean / min / max) | 4,193 B / 576 B / 15,342 B | 4,415 B / 397 B / 22,872 B |
| 10s Bitrate Range (CBR) | 1,035.6 – 1,060.5 kbps | 1,038.1 – 1,058.2 kbps |

**Forensic significance of 0.020 bpp CBR:**  
The DVR enforces a tight **~1.05 Mbps constant bitrate** across 1920×1080p25. Every P-frame receives on average only **~4.2–4.4 KB**, whereas I-frames (every 2.0 s) receive **~46–57 KB** (~10–13× more bits). Consequently, **I-frames and immediately preceding/following keyframes often preserve noticeably cleaner spatial detail** than deep P-frames unless motion compensation carries clean detail forward.

## Integrity & Timestamp Anomalies

- **HEVC Bitstream Errors:** **0** decoding/syntax errors across both clips (`ffmpeg -v error -map 0:v:0 -f null -`).
- **Muxer/DTS Warnings:** 23 `non monotonically increasing dts to muxer` warnings per file.
- **PTS Delta Distribution:** Median **40 ms** (exact 25 fps), but Dahua's DHAV container snaps certain timestamps to integer-second boundaries, causing:
  - Clip 1: 17 zero-delta (`0 ms`), 5 negative-delta (min `-320 ms`), 6 large-delta (max `+400 ms`).
  - Clip 2: 18 zero-delta (`0 ms`), 5 negative-delta (min `-320 ms`), 6 large-delta (max `+360 ms`).
- **Clip Boundary Continuity:** Clip 2 starts at `1797990900000 ms`, which is **−80 ms** relative to Clip 1's last reported PTS (`1797990900080 ms`) due to the same integer-second jitter; both clips represent a continuous 10-minute segment (`01:50:00Z – 02:00:00Z`).
- **Visual Frame Index Integrity:** All sequential forensic operations index frames by **exact decode order (`frame_idx` 0..7499)** rather than raw jittered PTS.
