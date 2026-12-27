# Multi-Camera Analysis & Synchronization Report (Full 8-Camera Investigation)

**Manifest:** [`originals/ALL_56_FILE_MANIFEST.csv`](file:///home/antigravity/CCTV_FORENSIC_PROJECT/originals/ALL_56_FILE_MANIFEST.csv)  
**Overview Sheet:** [`cross_camera_analysis/all_8_cameras_preview.png`](file:///home/antigravity/CCTV_FORENSIC_PROJECT/cross_camera_analysis/all_8_cameras_preview.png)  
**Activity Timeline:** [`cross_camera_analysis/all8_cameras_activity_timeline.png`](file:///home/antigravity/CCTV_FORENSIC_PROJECT/cross_camera_analysis/all8_cameras_activity_timeline.png)  
**Event Sheet:** [`cross_camera_analysis/all8_top_events_contact_sheet.png`](file:///home/antigravity/CCTV_FORENSIC_PROJECT/cross_camera_analysis/all8_top_events_contact_sheet.png)

## 56-File Recording Inventory (`DH-XVR51086684`)

All **56 / 56 `.dav` files (2.306 GB)** from Google Drive folder `1h2UCySBaoloog97YiHYhvHkjZUW3AFgS` were downloaded read-only (`chmod 444`), SHA-256 verified, and `ffprobe`-inspected with **zero format anomalies**:
- **Container / Codec:** Dahua `DHAV` wrapping `1920×1080p25` H.265/HEVC (`Main@L4.1`, `yuv420p`, ~`1,130 kbps` overall CBR, fixed GOP=50, 0 B-frames) + `8 kHz` mono `pcm_alaw` audio.
- **Coverage:** 8 cameras × 7 contiguous segments (`01:40:00Z – 02:14:00Z`, **34.0 minutes / ~2,040 s per camera**, ~408,000 total frames across the DVR).
- **Clock Sync:** All 8 channels share the master DVR clock within **±1 second** (`01:49:59Z – 01:50:00Z` on segment `01-50_01-55`).

## Camera-by-Camera Viewpoint & Activity Summary (`8,169` I-Frames Scanned)

| Camera | OSD ID | Viewpoint / Environment | Primary Activity Observed (`01:40–02:14Z`) |
| :--- | :--- | :--- | :--- |
| **`cam1`** | `DH-XVR51086684-0` | Outdoor courtyard, driveway & backlit gate alcove | Drifting night fog/mist (`01:52+`); transient dust/silk strand at `02:04:34Z` (ruled out as tampering) |
| **`cam2`** | `DH-XVR51086684-1` | Outer corner slab, tree stump & dark road | Static (`max td_frac = 0.0000`, zero significant motion events) |
| **`cam3`** | `DH-XVR51086684-2` | **Indoor storage room / workshop** (clear, no fog) | **PRIMARY INCIDENT:** Tampering attack with shovel (`01:50:19–01:50:46Z`, **suspect face visible `01:50:21Z`**), returned and covered with yellow cloth/fabric (`01:57:27–01:57:39Z`) |
| **`cam4`** | `DH-XVR51086684-3` | Exterior yard with green tarp & overhanging branches | Swaying tree foliage in wind (`max blob = 872` on hanging leaves) |
| **`cam5`** | `DH-XVR51086684-4` | Exterior alley / dirt road & brick wall | Static; slight light/fog shift (`max td_frac = 0.0003`) |
| **`cam6`** | `DH-XVR51086684-5` | Main exterior metal gate & brick courtyard (clear) | Minor upper-edge floodlight/mist flare (`01:48–01:53Z`), no person crossing gate |
| **`cam7`** | `DH-XVR51086684-6` | IR night monochrome rooftop overview | Dense swirling night fog/mist illuminated by IR (`01:45:30+`) |
| **`cam8`** | `DH-XVR51086684-7` | Rooftop overview across night field | Dense swirling night fog/mist (`01:45:30+`) |

## Synchronized Cross-Camera Check (`synchronized_frames/`)

Four synchronized 8-camera snapshots (`sync_all8_01-50-30.png`, `01-50-42.png`, `01-57-30.png`, `01-57-40.png`) confirm that **only `cam3` provides a direct line of sight to the suspect**, as he entered and tampered with the indoor storage room during heavy outdoor fog. No person was observed crossing the exterior gates (`cam1`, `cam5`, `cam6`) during the same timestamps.


---

## Addendum — Verified 3-Camera Synchronization & Entry/Exit Path

- **DVR Clock Sync:** Verified `±1 s` via `01:48:01–04` audio impact marker (`CAM1` RMS `1039.6`, `CAM3` RMS `8364.7`).
- **Simultaneous Dual-Subject Confirmation:** `CAM1` (`01:50:28`, Person 2 at alcove corner) + `CAM3` (`01:50:26–46`, Person 1 striking camera indoors) + `CAM7` (`01:48:39`, both subjects visibly separated walking together).
- **No-Sighting Verification:** Ultra-sensitive glare-masked local-median scanning (`scripts/25_ultra_sensitive_cam6_cam5_cam2_cam1_timeline.py`, `threshold=4.5`) confirmed zero human passages in `CAM2`, `CAM5`, and `CAM6`; high-pass anomaly scanning (`scripts/23_find_all_people_and_2nd_cam.py`) confirmed zero human passages in `CAM4` and `CAM8`.
- **Path:** Pre-`01:40` arrival (outside recording) → `CAM1` brick corner (`01:40–01:48`, P2) → `CAM7` yard (`01:48:37–44`, P1+P2; `01:49:18–59`, P1) → `CAM3` indoor attack (`01:50:19–01:57:39`, P1) simultaneous w/ `CAM1` lookout (`01:50:16–02:06:20`, P2) → `CAM1` empty (`02:09:30–02:13:50`) → `CAM7` **North Exit** with white sack & bucket (`02:10:01–53`, P1).
