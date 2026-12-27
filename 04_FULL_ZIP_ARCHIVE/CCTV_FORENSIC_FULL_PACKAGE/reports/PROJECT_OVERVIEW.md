# Project Overview — CCTV Video Forensics & Restoration

**Project Directory:** `/home/antigravity/CCTV_FORENSIC_PROJECT`  
**Source Evidence:** `cam1_01-50_01-55.dav` and `cam1_01-55_02-00.dav` (Dahua XVR5108, `DH-XVR51086684-0`)  
**Recording Window:** `2026-12-23T01:50:00Z` – `2026-12-23T02:00:00Z` (10 continuous minutes, 15,000 video frames, 7,500 audio packets)

## Directory Map

| Directory | Contents |
| :--- | :--- |
| `originals/` | Read-only (`chmod 444`) `.dav` source files + `FILE_MANIFEST.csv` |
| `metadata/` | `ffprobe` JSON, `mediainfo`, `exiftool`, hex headers, packet CSVs, decode logs, WAV audio extracts |
| `manifests/` | Evidence manifest copy |
| `extracted_frames/camera_01/` | Overview samples, motion peaks, top structural diff candidates, acoustic peaks, dense sequences (`seqA`, `seqBest_f1900`, `seqC_hazy`, `seqD_clip2`) |
| `quality_analysis/` | Full 15k-frame motion scan CSV, 1 Hz YuNet/high-pass CSV, 5 Hz new-edge CSV, quality ranking CSV, audio stats, timeline plots, 60-tile contact sheet, ROI map |
| `conservative_restoration/` | Stage-by-stage conservative outputs (`00`–`06`) + full-frame DCP dehazing |
| `multi_frame_restoration/` | 15-frame ECC-aligned temporal median, trimmed mean, shift-and-add 2× SR, alignment manifests |
| `experimental_ai_restoration/` | Stamped AI outputs (`SPAN x4`, `Real-ESRGAN x2`, `GFPGAN v1.4`, `CodeFormer`, `RestoreFormer++`) + raw unwatermarked copies + `ai_provenance_log.json` |
| `comparisons/` | Validation metrics CSV, inter-model divergence JSON, dehaze/ROI/hallucination sheets |
| `models/` | 7 verified ONNX models with SHA-256 records |
| `scripts/` | Reproducible numbered Python pipeline (`01_` through `07_`) |
| `logs/` | Hardware & ONNX CPU benchmarks, schema inspection |
| `reports/` | All 12 formal forensic markdown reports |
| `final_deliverables/` | Original reference frames, `FINAL_VISUAL_COMPARISON_CONTACT_SHEET.png`, `AI_FACE_HALLUCINATION_AUDIT.png` |
| `.agents/skills/` | 9 reusable project-specific forensic skill instruction files |

## Deliverables Index

1. [`PROJECT_OVERVIEW.md`](file:///home/antigravity/CCTV_FORENSIC_PROJECT/reports/PROJECT_OVERVIEW.md)
2. [`CLOUD_ENVIRONMENT_REPORT.md`](file:///home/antigravity/CCTV_FORENSIC_PROJECT/reports/CLOUD_ENVIRONMENT_REPORT.md)
3. [`HARDWARE_BENCHMARK.md`](file:///home/antigravity/CCTV_FORENSIC_PROJECT/reports/HARDWARE_BENCHMARK.md)
4. [`EXECUTION_LIMITATIONS.md`](file:///home/antigravity/CCTV_FORENSIC_PROJECT/reports/EXECUTION_LIMITATIONS.md)
5. [`INSTALLATION_REPORT.md`](file:///home/antigravity/CCTV_FORENSIC_PROJECT/reports/INSTALLATION_REPORT.md)
6. [`MODEL_COMPATIBILITY_REPORT.md`](file:///home/antigravity/CCTV_FORENSIC_PROJECT/reports/MODEL_COMPATIBILITY_REPORT.md)
7. [`VIDEO_METADATA_REPORT.md`](file:///home/antigravity/CCTV_FORENSIC_PROJECT/reports/VIDEO_METADATA_REPORT.md)
8. [`FRAME_SELECTION_REPORT.md`](file:///home/antigravity/CCTV_FORENSIC_PROJECT/reports/FRAME_SELECTION_REPORT.md)
9. [`IMAGE_QUALITY_REPORT.md`](file:///home/antigravity/CCTV_FORENSIC_PROJECT/reports/IMAGE_QUALITY_REPORT.md)
10. [`MULTI_CAMERA_REPORT.md`](file:///home/antigravity/CCTV_FORENSIC_PROJECT/reports/MULTI_CAMERA_REPORT.md)
11. [`RESTORATION_METHODS_REPORT.md`](file:///home/antigravity/CCTV_FORENSIC_PROJECT/reports/RESTORATION_METHODS_REPORT.md)
12. [`AI_RESTORATION_REPORT.md`](file:///home/antigravity/CCTV_FORENSIC_PROJECT/reports/AI_RESTORATION_REPORT.md)
13. [`FORENSIC_VALIDATION_REPORT.md`](file:///home/antigravity/CCTV_FORENSIC_PROJECT/reports/FORENSIC_VALIDATION_REPORT.md)
14. [`FINAL_FINDINGS.md`](file:///home/antigravity/CCTV_FORENSIC_PROJECT/reports/FINAL_FINDINGS.md)
