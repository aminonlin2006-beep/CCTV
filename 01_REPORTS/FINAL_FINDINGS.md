# Final Forensic Findings (Complete 56-File, 8-Camera Investigation)

**Date:** 2026-12-26  
**DVR System:** Dahua XVR5108 (`DH-XVR51086684`), 8 channels (`cam1`–`cam8`), `01:40:00Z – 02:14:00Z` (**56 `.dav` files, 2.306 GB**)

## Executive Incident Conclusion

Full multi-camera analysis of all **56 recordings (`8,169` I-frames scanned across 34 minutes × 8 cameras, plus dense 25 fps extraction of key events)** identified the **primary evidentiary incident on `cam3` (`DH-XVR51086684-2`, indoor storage room)**:

| Timestamp (UTC) | Camera | Frame(s) | Verified Event |
| :--- | :--- | :--- | :--- |
| `01:40:00 – 01:50:18` | `cam3` | `f00000–f00450` | Completely static indoor storage room baseline |
| **`01:50:19 – 01:50:20`** | **`cam3`** | `f00475–f00508` | Long wooden handle / shovel pole enters bottom-right frame |
| **`01:50:21.04 – 01:50:22.08`** | **`cam3`** | **`f00526–f00552`** | **REAL HUMAN SUSPECT VISIBLE** (white knit hat/cap, dark jacket, light-blue shirt, shielding eyes/brow with bare right hand) |
| **`01:50:26 – 01:50:27`** | **`cam3`** | `f00656–f00686` | Suspect raises dirty white-stained metal **shovel** directly toward `cam3` |
| **`01:50:28 – 01:50:46`** | **`cam3`** | `f00700–f01150` | `cam3` is knocked off-angle and manually rotated by hand to point sideways at upper wall/shelves/ceiling |
| **`01:57:27 – 01:57:39`** | **`cam3`** | `f03675–f03975` | Suspect returns and drapes/wraps a **yellow/tan cloth or glove** over the lens, blinding `cam3` through `02:14:00Z` |
| `02:04:34` | `cam1` | `f06850–f06905` | Transient vertical mist/spider-silk strand ruled out as tampering Pole |

> **Storyboard Deliverable:** [`CAM3_INCIDENT_STORYBOARD.png`](file:///home/antigravity/CCTV_FORENSIC_PROJECT/final_deliverables/cam3_suspect/CAM3_INCIDENT_STORYBOARD.png)  
> **Tracked Head Timeline:** [`CAM3_SUSPECT_BEST_FRAMES_TIMELINE.png`](file:///home/antigravity/CCTV_FORENSIC_PROJECT/final_deliverables/cam3_suspect/CAM3_SUSPECT_BEST_FRAMES_TIMELINE.png)

## Best Authentic Suspect Frames

1. **`cam3_01-50_01-55.dav` frame `f00542` (`01:50:21.68Z`)** — Best lower-face visibility (straight/arched nose bridge & tip, thick dark mustache/upper lip, under-eye cheek shadow, light-blue shirt collar, white knit cap, right hand over brow).
2. **`cam3_01-50_01-55.dav` frame `f00535` (`01:50:21.40Z`)** — Best side profile (white knit cap contour, right ear, nose tip, dark jacket, thumb tucked up under cap brim).
3. **`mf_masked_trimmed_mean.png` (`f00528–f00534`, 6-frame head-only masked fusion, anchor `f00532`)** — Cleanest noise-reduced authentic multi-frame profile (**noise σ `0.581 → 0.444`, `−23.6%`** without doorframe ghosting!).

## Four-Tier Evidentiary Classification

### A. Genuine Information Preserved from Source Data (`cam3` originals)
- Adult male-appearing individual entering the indoor storage room bottom-right corner (`f00526–f00552`).
- Headwear: **Folded white knit beanie / skullcap / cloth cap**.
- Clothing: **Dark charcoal outer jacket/coat** over a **light-blue crew/collared shirt**.
- Facial features **actually visible** (partially unoccluded): prominent straight/slightly arched **nose bridge & tip**, **right ear**, cheek/jaw contour, and **thick dark mustache / upper-lip facial hair**.
- Weapon/tool used: **dirty/white-stained metal shovel with long wooden handle**; secondary occlusion item: **yellow/tan textured cloth/glove** (`01:57:29Z`).
- All **56 original `.dav` files** remain unmodified (`chmod 444`) with SHA-256 checksums recorded in [`ALL_56_FILE_MANIFEST.csv`](file:///home/antigravity/CCTV_FORENSIC_PROJECT/originals/ALL_56_FILE_MANIFEST.csv).

### B. Information Enhanced Through Signal Processing
- **Conservative NLM Denoising (`f00535`, `f00542`):** Best overall faithful baseline — **`SSIM = 0.9479 / 0.9474`**, **`PSNR = 39.04 / 39.17 dB`**, **`edge_corr = 0.9899 / 0.9909`**, removing HEVC color chroma blotches cleanly without altering geometry.
- **Directional Motion-Blur Richardson-Lucy (`f00542`):** Uses measured head velocity (`11.7 px/f`) to slightly crisp the nose bridge, mustache, hand, and collar (`SSIM = 0.8479`, `edge_corr = 0.8525`).
- **Head-Only Masked 6-Frame Fusion (`f00528–f00534`):** Reduced noise **`−23.6%`** (`0.581 → 0.444`, `SSIM = 0.8700`, `PSNR = 29.53 dB`) after eliminating the stationary doorframe ghosting failure seen in unmasked ECC alignment.
- **Full-Frame DCP Dehazing (`cam1` `f04500`):** Substantially attenuated outdoor milky fog veil without inventing structure.

### C. Details Estimated or Synthesized by AI *(Not Verified Original)*
- **`SPAN-Kendata x4` (on clean NLM `f535`/`f542`):** Highest neural fidelity (**`SSIM = 0.9438 / 0.9427`**, **`edge_corr = 0.9884 / 0.9895`**), minimal visible distortion, though 4× micro-edges are synthesized.
- **`Real-ESRGAN x2` (on clean NLM `f535`/`f542`):** Smooths fine textures (`SSIM = 0.9255 / 0.9280`, `edge_corr = 0.9604 / 0.9718`); painterly smoothing observed on `cam1` brick/gate textures.
- **`GFPGAN v1.4`, `CodeFormer` (`w=0.5/0.75/0.9`), `RestoreFormer++`:**
  - When fed **ghosted multi-frame input (`subwinB_f542`)**, generative face priors severely hallucinated **hair over the white knit cap** and spurious skin contours!
  - Even on **clean single-frame `f535`/`f542`**, independent models diverged strongly at edges/highlights (`max 3-model pixel std = 88.6 / 109.5`, `CodeFormer` green knuckle tint spots, `RestoreFormer++` speckled skin pores; `f535` `RestoreFormer++` `SSIM = 0.7350`, `edge_corr = 0.8191`).
  - **Controlled non-face test (`cam1` `gate_yunet_fp`):** Models disagreed sharply (`edge_corr = 0.490`, `SSIM = 0.567`) on metal gate bars.
  - **All AI face outputs are strictly segregated, stamped red, and MUST NOT be used for positive identification.**

### D. Information That Cannot Be Recovered from This Footage
- **Eyes, eyebrows, and upper forehead** during `01:50:21Z` (physically occluded behind the suspect's bare right hand and forearm).
- **Lower chin / mouth opening / jaw edge** in `f00540–f00550` (occluded behind the diagonal white doorframe edge).
- **Identity of the suspect during the `01:57:27Z` return** (yellow/tan cloth directly covers the lens).
- **Highlighted pixels clipped to `255`** by unshielded floodlights (`cam1` alcove, `cam3` ceiling glare).
- **Ground-truth verification:** No reference photograph exists; objective accuracy of any AI-synthesized detail cannot be established.


---

## Addendum — Full 3-Camera, 2-Person Entry/Exit Path & Reconstruction (Completed)

Across all 56 `.dav` files (8 cameras, `01:40:00Z–02:14:00Z`, `chmod 444` untouched), ultra-sensitive fog-invariant high-pass anomaly scanning confirmed **exactly 3 active cameras** and **2 distinct simultaneous individuals**:

- **`CAM1` (`-0`, Courtyard/Alcove) — Person 2 (Lookout):** Already behind the left brick alcove corner at `01:40:00`; active with blue-white flashlight (`01:40:39`, `01:44:30`, `01:47:18–23`, `01:48:00–28`); **simultaneously active at `01:50:28` (`f00700`, `max_px=125.3` at `01:50:31.6`) while Person 1 smashes `CAM3` indoors**; last seen `02:06:20`; empty by `02:09:30–02:13:50`.
- **`CAM7` (`-6`, IR Yard Overview) — Person 1 + Person 2 Together & Exit:**
  - `01:48:37–44` (`f05475 @ 01:48:39`): **Both people together** — Person 1 (bright IR-reflective white knit beanie, jacket) in front; Person 2 (dark head/no white cap, dark IR-absorbing jacket, pale trousers) directly behind.
  - `01:49:18–59` (`f06525 @ 01:49:21`): Person 1 searches buckets, exits bottom edge toward `CAM3` (`01:49:56–59`).
  - `02:10:01–53` (`f00050 @ 02:10:02`, `f00850 @ 02:10:34`): Person 1 emerges from `CAM3` side carrying a **large white sack/bag** + second item, returns briefly to shed, then exits straight **north** carrying a bucket/bag (`02:10:48–53`).
- **`CAM3` (`-2`, Indoor Storage Room) — Person 1:** Pole `01:50:19`, head/face `01:50:21–22` (`f00535`, `f00542`), shovel strike & rotation `01:50:26–46`, blue LED `01:53–54`, yellow cloth cover `01:57:27–39`, audio slam `01:59:47`.
- **`CAM2`/`CAM4`/`CAM5`/`CAM6`/`CAM8`:** Verified zero human sightings (closed gates, swaying leaves/branches, lamp halos, fog scatter).

Deliverables & metrics saved to:
- `final_deliverables/cam1_cam7_reconstruction/FULL_3CAM_ENTRY_EXIT_PATH_STORYBOARD.png`
- `final_deliverables/cam1_cam7_reconstruction/CAM1_PERSON2_01-47-22_RECONSTRUCTION.png`
- `final_deliverables/cam1_cam7_reconstruction/CAM1_PERSON2_01-50-28_RECONSTRUCTION.png`
- `final_deliverables/cam1_cam7_reconstruction/CAM7_BOTH_PEOPLE_01-48-39_RECONSTRUCTION.png`
- `final_deliverables/cam1_cam7_reconstruction/CAM7_PERSON1_01-49-21_RECONSTRUCTION.png`
- `final_deliverables/cam1_cam7_reconstruction/CAM7_PERSON1_EXIT_BAG_02-10-02_RECONSTRUCTION.png`
- `final_deliverables/cam1_cam7_reconstruction/CAM7_PERSON1_FRONTAL_02-10-34_RECONSTRUCTION.png`
- `reports/cam1_cam7_restoration_metrics.csv`
- `experimental_ai_restoration/cam1_and_cam7/` (red-banner stamped `AI-ESTIMATED / NOT VERIFIED ORIGINAL DETAIL`)


---

## Addendum — `newdiv` Extended `CAM1` Verification (`02:14:00–02:59:00`)

All 9 newly uploaded `CAM1` files inside Drive folder `newdiv` (`cam1_02-14_02-19.dav` through `cam1_02-54_02-59.dav`, 45 min, 382 MB) were downloaded to `originals/newdiv/`, locked `chmod 444`, hashed (`manifests/NEWDIV_CAM1_MANIFEST.csv`), and scanned:

- **Audio (1 Hz, 2,700 s):** Max RMS = `273.7` (`02:53:45`), peak = `1376` — quiet ambient only (no bangs/footsteps/voices comparable to `01:48:01` RMS `1039.6` or `02:01:48` RMS `810.9`).
- **Video (1,350 I-frames + 90-tile 30 s pillar CLAHE timeline):** **Zero human sightings and zero returns.** The brick alcove corner behind which Person 2 stood until `02:06:20` remains completely empty through `02:59:00`, and all visible doors/gates remain closed.
- **Top anomaly check (`02:19:34`, `f00850`):** Verified at 5 fps (`verify_02-19-34_blob.png`) as a single-frame close-range falling leaf/insect streak (absent in `02:19:33.80` and `02:19:34.20`).
- **Remaining gap for entry/exit:** Because Person 2 was already present at `01:40:00` and Person 1 exited north on `CAM7` at `02:10:53`, the next most informative exports are **`CAM1` (`01:00–01:40`)**, **`CAM7` (`01:00–01:40` and `02:14–03:00`)**, and optionally **`CAM4`/`CAM5` (`01:00–01:40`)**.


---

## Addendum — Missed `CAM3` Second Appearance (`01:56:32–01:56:42`) & Earlier Events Found After User Catch

After scanning the previously skipped 6m40s gap (`01:50:45–01:57:32`) at 5 fps (`scripts/33_scan_cam3_full_gap_01-50-45_to_01-57-30.py`, `scripts/34`, `scripts/35`):

1. **`01:51:06.20` (`f01655`):** The bright blue LED light inside the rotated `CAM3` storage room actually turned ON at **`01:51:06`** (correction to earlier `01:53:02` estimate) and stayed ON continuously until `01:57:27.44`.
2. **`01:56:32.00–01:56:41.80` (`f02300–f02545`) — `CAM3` Second Appearance (Person 1):** Full, crisp right-side profile and upper body visible against the brick wall (`Pars Babak ISO 68` bucket on left). Sharpest frame **`f02450` (`01:56:38.00`, `lap=911.3`)** shows folded **white knit cap**, **right ear, sideburn, brow, nose profile, dark mustache/short beard shadow**, hand raised near mouth/chin, dark charcoal/navy jacket, light inner layer. Reconstructed via color-balance/de-blue + bilateral + NLM + CLAHE, luma-only de-blued CLAHE, **9/9 masked ECC fusion**, and red-banner stamped `SPAN-Kendata x4` / `Real-ESRGAN x2`.
   - Uploaded to Drive `03_CAM3_SUSPECT`:
     - `CAM3_SECOND_APPEARANCE_HEAD_MASTER_f02450.png` (`1ArlCCE4fB3QWxTvuvEFbxwWCIAp73KIK`)
     - `CAM3_SECOND_APPEARANCE_f02450_RECONSTRUCTION.png` (`189_sN8drh4v8JSiEyPqROAIJemFmLQTu`)
     - `CAM3_SECOND_APPEARANCE_f02495_RECONSTRUCTION.png` (`1o_0WU1Lm2tG5ZeH1-4NTu15TUBR6oFOl`)
     - `cam3_01-56-32_to_43_5fps_enhanced_zoom.png` (`1BnDjdHaW56MjxvHZVBTyXCE3_EH5aUCE`)
     - `cam3_01-57-06_to_10_6fps_bottomleft.png` (`1qq5WWeM9Jg-onDbJyIL5ReqEUZN7uIGs`)
3. **`01:57:07.76–01:57:08.08` (`f03194–f03202`):** Warm orange/yellow object/cloth/hand flashes past the bottom-left corner next to the `Pars Babak ISO 68` bucket, 19 seconds before covering the lens at `01:57:27.44`.
