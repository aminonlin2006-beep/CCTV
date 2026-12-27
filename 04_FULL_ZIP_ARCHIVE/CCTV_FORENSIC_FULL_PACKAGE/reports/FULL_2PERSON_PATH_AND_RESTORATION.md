# FULL 3-CAMERA, 2-PERSON FORENSIC PATH & RECONSTRUCTION REPORT

**Recording Date:** `2026-12-23` | **Time Window:** `01:40:00Z – 02:14:00Z`  
**DVR System:** Dahua `DH-XVR51086684` (8 channels, **56/56 `.dav` files**, `2.306 GB`, `chmod 444` read-only intact)  
**Verified Master Clock Sync:** `±1 s` (confirmed via `01:48:01–04` simultaneous audio bang on `CAM1` RMS `1039.6` & `CAM3` RMS `8364.7`)  
**Ground Truth Disclaimer:** Original unblurred/uncompressed ground-truth images do **not** exist. Fidelity metrics (`PSNR`, `SSIM`, `edge_corr`) measure faithfulness to compressed H.265 source pixels—**not** objective identity proof.

---

## 1. Executive Summary — Which Cameras Have the Suspects?

All 8 cameras across all 56 `.dav` files (~34 minutes each, ~408,000 total frames) were forensically inspected via I-frame/high-pass fog-invariant anomaly scanning, ultra-sensitive glare-masked local-median detection (`threshold=4.5`), P-frame bitrate forensics, and 1 Hz audio RMS scanning across all 16,311 audio seconds.

| Camera | Role | Suspect Trace? | Verified Status |
| :--- | :--- | :---: | :--- |
| **`CAM1`** (`-0`) | Courtyard, driveway, brick alcove corner | **YES (Person 2)** | Active behind left brick alcove corner `01:40:00–02:06:20`, **simultaneously** with `CAM3` attack at `01:50:28` |
| **`CAM7`** (`-6`) | Rooftop IR monochrome yard overview | **YES (Person 1 + Person 2)** | **Both people together** `01:48:37–44`; Person 1 buckets `01:49:18–59`; **Person 1 exit north with white bag/sack `02:10:01–53`** |
| **`CAM3`** (`-2`) | Indoor storage room (clear, color) | **YES (Person 1)** | Pole `01:50:19`, head/face `01:50:21–22`, shovel knock/rotate `01:50:26–46`, blue LED `01:53–54`, yellow cloth cover `01:57:27–39` |
| `CAM2` (`-1`) | Corner slab / tree stump / road | **NO** | Zero human sightings (leaves/glare only) |
| `CAM4` (`-3`) | Green tarp / hanging branches | **NO** | Zero human sightings (swaying branches only) |
| `CAM5` (`-4`) | Alley / white closed gate | **NO** | Zero human sightings (lamp halo; distant audio `01:53–55`) |
| `CAM6` (`-5`) | Exterior brick courtyard / double metal gates | **NO** | Zero human sightings (gates stayed closed) |
| `CAM8` (`-7`) | Rooftop field / heavy fog | **NO** | Zero human sightings (fog/light scatter only; distant audio `01:53–55`) |

---

## 2. Full 3-Camera Entry, Incident & Exit Storyboard

![3-Camera Entry, Incident & Exit Storyboard](/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/b1f232fa-3866-4921-a24c-02f31828a471/FULL_3CAM_ENTRY_EXIT_PATH_STORYBOARD.png)

### Complete Chronological Path (`2026-12-23`)

1. **Pre-`01:40:00` (Outside supplied footage):** Entry into the courtyard alcove occurred prior to the first provided clip (`cam1_01-40_01-45.dav`). Main gates in `CAM1` and `CAM6` remain closed throughout `01:40:00–02:14:00`.
2. **`01:40:00–01:48:28` — `CAM1` (Person 2):** Already present behind the left brick corner of the gate alcove (`x≈1440–1520, y≈380–520`). Observed stepping, bending, and flashing a blue-white flashlight/headlamp (`01:40:39`, `01:44:30`, `01:47:18–23`, `01:48:00–28`).
3. **`01:48:01–01:48:04` — Audio Sync Marker (`CAM1` + `CAM3`):** Loud simultaneous exterior/structural impact heard on `CAM1` (RMS `1039.6`, peak `8448`) and empty `CAM3` (RMS `8364.7`, peak `32256`).
4. **`01:48:37–01:48:44` — `CAM7` (BOTH Person 1 & Person 2 TOGETHER):**
   - **Person 1** (bright IR-reflective **white knit beanie**, jacket) enters from bottom-center beside stacked white buckets (`01:48:36.8`).
   - **Person 2** (**dark head/hair, NO white beanie**, dark IR-absorbing jacket, **pale IR-reflective trousers**) emerges directly behind Person 1 (`f05475 @ 01:48:39`).
5. **`01:49:18–01:49:59` — `CAM7` (Person 1):** Searches/handles items near the buckets (`f06525 @ 01:49:21`, crisp side profile showing dark-trimmed footwear with white soles/socks). Picks up an item (`01:49:50–55`) and walks downward off the bottom edge (`01:49:56–59`) toward the `CAM3` storage room.
6. **`01:50:16–01:50:48` — `CAM1` (Person 2) SIMULTANEOUS with `CAM3` (Person 1):**
   - **Proof of 2 simultaneous individuals:** While Person 1 smashes `CAM3` indoors (`01:50:19–46`), **Person 2 is visibly active behind the `CAM1` brick pillar** (`f00700 @ 01:50:28` upright, dark hair/bare head, dark jacket, pale trousers; `max_px=125.3` at `01:50:31.6`).
7. **`01:50:19–01:57:39` — `CAM3` (Person 1):**
   - `01:50:19`: Pole enters. `01:50:21.04–22.08` (`f00526–f00552`): male suspect visible (folded **white knit cap**, dark charcoal jacket, light-blue shirt; nose bridge/tip, right ear, cheek, thick dark mustache — best authentic frames: **`f00535`**, **`f00542`**).
   - `01:50:26–46`: Raises dirty white-stained metal shovel, strikes and rotates `CAM3` off-angle (`RMS=15,349`).
   - `01:53:02–01:54:34`: Blue LED/flashlight glow inside rotated `CAM3` (exterior distant audio bursts on `CAM5`/`CAM6`/`CAM8`, loudest `CAM5` `RMS=2796`).
   - `01:57:27–39`: Blue LED left corner → hand drapes yellow/tan cloth over `CAM3` lens (`RMS=11,638`), blinding `CAM3` until `02:14:00`. `01:59:47`: Loud slam (`RMS=8,230`).
8. **`02:00:00–02:06:20` — `CAM1` (Person 2):** Continued silhouettes/activity behind `CAM1` alcove corner (`02:00:30`, `02:04:30`, `02:05:50`, `02:06:20`). Heavy fog partially obscures `02:06:30–02:09:00`; corner is **clearly empty from `02:09:30` to `02:13:50`**.
9. **`02:10:01–02:10:53` — `CAM7` (Person 1 — EXIT NORTH):**
   - `02:10:01–03` (`f00050`): Emerges from `CAM3` side carrying a **large white sack/bag** in extended hand + smaller item in other hand.
   - `02:10:33–35` (`f00850`): Walks straight back down toward shed (full frontal).
   - `02:10:48–53`: Exits straight **north/upward** into the fog/dark field carrying a bucket/bag in right hand.

---

## 3. Reconstructed Visual Evidence Boards

### `CAM1` — Person 2 (Flashlight @ `01:47:22.8` & Simultaneous Lookout @ `01:50:28`)
![CAM1 Person 2 01:47:22](/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/b1f232fa-3866-4921-a24c-02f31828a471/CAM1_PERSON2_01-47-22_RECONSTRUCTION.png)
![CAM1 Person 2 01:50:28](/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/b1f232fa-3866-4921-a24c-02f31828a471/CAM1_PERSON2_01-50-28_RECONSTRUCTION.png)

### `CAM7` — Both People Together (`01:48:39`) & Person 1 Profile (`01:49:21`)
![CAM7 Both People 01:48:39](/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/b1f232fa-3866-4921-a24c-02f31828a471/CAM7_BOTH_PEOPLE_01-48-39_RECONSTRUCTION.png)
![CAM7 Person 1 01:49:21](/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/b1f232fa-3866-4921-a24c-02f31828a471/CAM7_PERSON1_01-49-21_RECONSTRUCTION.png)

### `CAM7` — Person 1 Exit Carrying White Sack (`02:10:02`) & Frontal Walk (`02:10:34`)
![CAM7 Person 1 Exit Bag 02:10:02](/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/b1f232fa-3866-4921-a24c-02f31828a471/CAM7_PERSON1_EXIT_BAG_02-10-02_RECONSTRUCTION.png)
![CAM7 Person 1 Frontal 02:10:34](/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/b1f232fa-3866-4921-a24c-02f31828a471/CAM7_PERSON1_FRONTAL_02-10-34_RECONSTRUCTION.png)

---

## 4. Quantitative Validation Summary (`cam1_cam7_restoration_metrics.csv`)

| Target | Best Faithful Method | PSNR (dB) | SSIM | `edge_corr` | Critical Forensic Finding |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `cam1_p2_01-47-22_f3570` | `mf_masked_9of9` / `cons_dcp_clahe` | `18.98` | `0.8095` | `0.9468` | Stationary lookout — masked 9-frame fusion preserves edges cleanly; `Real-ESRGAN x2` over-smoothed bricks (`edge=0.6095`) |
| `cam1_p2_01-50-28_f700` | `mf_masked_7of7` / `cons_dcp_clahe` | `14.77` | `0.6885` | `0.9435` | Simultaneous lookout frame — `Real-ESRGAN x2` dropped edge corr to `0.5403`; prefer `[B]` / `[B-MF]` |
| `cam7_both_people_01-48-39_f5475` | **`cons_dcp_clahe`** / `AI_SPAN_x4*` | `14.03` | `0.6752` | **`0.6958`** | Walking motion — global translation ECC blurred limbs (`edge=0.3917`). Use **single-frame `[B]`**! |
| `cam7_p1_profile_01-49-21_f6525` | `cons_dcp_clahe` / `mf_masked_5of5` | `13.34` | `0.5800` | **`0.9233`** | Nearly stationary at buckets — both `[B]` and `[B-MF]` preserve sharp outline |
| `cam7_p1_exit_bag_02-10-02_f50` | **`cons_dcp_clahe`** / `AI_SPAN_x4*` | `15.74` | `0.7003` | **`0.9527`** | Fast walk carrying bag — `mf_masked` smeared background (`edge=0.4290`). Use **single-frame `[B]`**! |
| `cam7_p1_frontal_02-10-34_f850` | **`cons_dcp_clahe`** / `AI_SPAN_x4*` | `15.11` | `0.6521` | **`0.9312`** | Walking frontal — `mf_masked` softened limbs (`edge=0.6846`). Use **single-frame `[B]`**! |

*\*AI outputs (`SPAN-Kendata x4`, `Real-ESRGAN x2`) are segregated under `experimental_ai_restoration/cam1_and_cam7/` and stamped `AI-ESTIMATED / NOT VERIFIED ORIGINAL DETAIL`. Face-hallucination GANs (`GFPGAN`, `CodeFormer`, `RestoreFormer++`) were **intentionally NOT applied** to `CAM1`/`CAM7` distant faces (10–18 px) to avoid inventing fake identities.*

---

## 5. Honest A–D Evidence Classification

- **[A] Genuine Source Data:** All 56 untouched `.dav` files (`chmod 444`), timestamps, audio RMS peaks, `CAM1` alcove activity (`01:40–02:06`), `CAM7` dual-person walk (`01:48:39`) and white-bag exit (`02:10:02–53`), and `CAM3` suspect profile/mustache/cap (`f00535`, `f00542`).
- **[B] Signal-Processed Enhancement:** Gentle DCP fog suppression, bilateral HEVC deblocking, NLM denoising, LAB CLAHE, Lanczos 2×, and target-masked multi-frame fusion (valid **only** on stationary frames with `edge_corr > 0.90`).
- **[C] AI-ESTIMATED / NOT VERIFIED:** `SPAN-Kendata x4` and `Real-ESRGAN x2` super-resolution outputs (and previously generated `CAM3` `GFPGAN`/`CodeFormer`/`RestoreFormer++` crops — **not** authoritative identity evidence).
- **[D] Unrecoverable Information:**
  - Exact entry prior to `01:40:00Z` (before recording starts).
  - Facial biometrics of `Person 1` on `CAM7` or `Person 2` on `CAM1`/`CAM7` (too distant / IR fog / low pixel count).
  - Periods of dense whiteout IR fog on `CAM7` (`01:52–01:56`, `02:05–02:08`, `02:11:30–02:13:50`) and `CAM3` after `01:57:39` (lens physically covered by yellow cloth).
  - Exact minute `Person 2` departed `CAM1` inside the fog window `02:06:30–02:09:00`.
