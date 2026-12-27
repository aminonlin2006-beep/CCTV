import os, shutil, cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJ = "/home/antigravity/CCTV_FORENSIC_PROJECT"
ART = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/b1f232fa-3866-4921-a24c-02f31828a471"
OUT = os.path.join(PROJ, "final_deliverables", "cam1_cam7_reconstruction")
os.makedirs(OUT, exist_ok=True)

def font(sz=16):
    for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"]:
        if os.path.exists(p): return ImageFont.truetype(p, sz)
    return ImageFont.load_default()

def font_reg(sz=13):
    for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"]:
        if os.path.exists(p): return ImageFont.truetype(p, sz)
    return ImageFont.load_default()

def load_tile(path, w=320, h=220):
    if not os.path.exists(path):
        im = Image.new("RGB", (w, h), (40, 40, 40))
        ImageDraw.Draw(im).text((10, h//2), "MISSING", fill=(255,80,80))
        return im
    bgr = cv2.imread(path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    p = Image.fromarray(rgb)
    # Fit preserving aspect ratio inside (w, h)
    p.thumbnail((w, h), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (w, h), (15, 17, 22))
    canvas.paste(p, ((w - p.width)//2, (h - p.height)//2))
    return canvas

# Build comprehensive 3-camera chronological Entry -> Incident -> Exit Storyboard
steps = [
    ("1. CAM1 | 01:40:00–01:48:28", "P2: Alcove Brick Corner", "Already present at 01:40:00\nFlashlight/headlamp flashes\n01:48:01 bang (CAM1+CAM3 sync)",
     os.path.join(PROJ, "conservative_restoration", "cam1_and_cam7", "cam1_p2_01-47-22_f3570_cons_dehaze_clahe.png"), (255, 170, 60)),
    ("2. CAM7 | 01:48:39 (f05475)", "BOTH: P1 + P2 Together", "P1: White knit cap (front)\nP2: Dark head, pale pants (rear)\nEnter yard from bottom edge",
     os.path.join(PROJ, "conservative_restoration", "cam1_and_cam7", "cam7_both_people_01-48-39_f5475_cons_dehaze_clahe.png"), (90, 230, 140)),
    ("3. CAM7 | 01:49:21 (f06525)", "P1: Yard Buckets Search", "Checks buckets/barrels\n01:49:56–59 exits bottom edge\ntoward CAM3 storage room",
     os.path.join(PROJ, "conservative_restoration", "cam1_and_cam7", "cam7_p1_profile_01-49-21_f6525_cons_dehaze_clahe.png"), (90, 210, 255)),
    ("4. CAM1 | 01:50:28 (f00700)", "P2: Simultaneous Lookout", "Active at brick corner EXACT\nSAME SECOND P1 smashes CAM3!\nProves 2 distinct individuals",
     os.path.join(PROJ, "conservative_restoration", "cam1_and_cam7", "cam1_p2_01-50-28_f700_cons_dehaze_clahe.png"), (255, 170, 60)),
    ("5. CAM3 | 01:50:21 (f00542)", "P1: Storage Room Entry", "White cap, dark jacket, blue shirt\nVisible nose, cheek, mustache\n01:50:26–46 hits CAM3 w/ shovel",
     os.path.join(PROJ, "conservative_restoration", "cam3_suspect", "f00542", "06_conservative_final_lanczos2x.png"), (255, 100, 100)),
    ("6. CAM3 | 01:57:27–39", "P1: Lens Covered (Yellow)", "Blue LED glow 01:53–54\nYellow cloth covers CAM3\n01:59:47 loud bang (RMS=8230)",
     os.path.join(PROJ, "cross_camera_analysis", "audio_event_sync", "sync_all8_audio_01-59-47.png"), (230, 200, 70)),
    ("7. CAM7 | 02:10:02 (f00050)", "P1: Exit w/ White Sack", "Emerges from CAM3 side\ncarrying large white bag/sack\nCAM1 corner empty by 02:09:30",
     os.path.join(PROJ, "conservative_restoration", "cam1_and_cam7", "cam7_p1_exit_bag_02-10-02_f50_cons_dehaze_clahe.png"), (90, 210, 255)),
    ("8. CAM7 | 02:10:34 (f00850)", "P1: Return + North Exit", "02:10:34 frontal walk to shed\n02:10:48–53 leaves NORTH into\nfog carrying bucket/bag",
     os.path.join(PROJ, "conservative_restoration", "cam1_and_cam7", "cam7_p1_frontal_02-10-34_f850_cons_dehaze_clahe.png"), (180, 140, 255)),
]

# Special crop for tile 6 (CAM3 quadrant top row 3rd col of sync sheet)
c3_cover_path = os.path.join(PROJ, "cross_camera_analysis", "audio_event_sync", "sync_all8_audio_01-59-47.png")
c3_tmp = os.path.join(OUT, "_tmp_c3_cover.png")
if os.path.exists(c3_cover_path):
    sy = cv2.imread(c3_cover_path)
    sh_h, sh_w = sy.shape[:2]
    # 4 cols x 2 rows; CAM3 is row 0 col 2
    cw, ch = sh_w // 4, sh_h // 2
    cv2.imwrite(c3_tmp, sy[0:ch, cw*2:cw*3])
    steps[5] = (steps[5][0], steps[5][1], steps[5][2], c3_tmp, steps[5][4])

# Canvas: 4 cols x 2 rows + header + bottom path schematic
W, H = 1420, 972
canvas = Image.new("RGB", (W, H), (14, 16, 22))
dr = ImageDraw.Draw(canvas)
dr.text((28, 16), "3-CAMERA FORENSIC ENTRY, INCIDENT & EXIT STORYBOARD  (2026-12-23 | DVR DH-XVR51086684 | ±1 s SYNC)",
        fill=(245, 248, 255), font=font(20))
dr.text((28, 44), "Verified Active Cameras: CAM1 (Courtyard/Alcove)  |  CAM7 (IR Yard Overview)  |  CAM3 (Indoor Storage Room)    —    CAM2/4/5/6/8: ZERO human sightings verified",
        fill=(165, 190, 220), font=font_reg(14))

tw, th = 316, 225
gap_x, gap_y = 32, 34
x_start, y_start = 28, 78

centers = []
for i, (hdr, sub, desc, pth, col) in enumerate(steps):
    r, c = divmod(i, 4)
    x0 = x_start + c * (tw + gap_x)
    y0 = y_start + r * (th + 110 + gap_y)
    # Card bg
    dr.rounded_rectangle([x0-4, y0-4, x0+tw+4, y0+th+100], radius=6, fill=(22, 26, 34), outline=col, width=2)
    tile = load_tile(pth, tw, th)
    canvas.paste(tile, (x0, y0))
    dr.text((x0+4, y0+th+8), hdr, fill=col, font=font(13))
    dr.text((x0+4, y0+th+28), sub, fill=(240, 242, 248), font=font(13))
    dr.text((x0+4, y0+th+48), desc, fill=(185, 195, 210), font=font_reg(11))
    centers.append((x0, y0, tw, th))

# Draw flow arrows between cards
for i in range(len(centers)-1):
    x0, y0, tw_, th_ = centers[i]
    x1, y1, _, _ = centers[i+1]
    if i != 3:
        # horizontal arrow
        ax, ay = x0 + tw_ + 4, y0 + th_//2
        bx, by = x1 - 4, y1 + th_//2
        dr.line([(ax, ay), (bx, by)], fill=(120, 220, 170), width=3)
        dr.polygon([(bx, by), (bx-9, by-6), (bx-9, by+6)], fill=(120, 220, 170))
    else:
        # connector row 0 col 3 -> row 1 col 0
        dr.line([(x0+tw_//2, y0+th_+102), (x0+tw_//2, y0+th_+118), (x1+tw_//2, y0+th_+118), (x1+tw_//2, y1-6)],
                fill=(120, 220, 170), width=3)

# Bottom schematic bar: route diagram
by0 = H - 134
dr.rounded_rectangle([28, by0, W-28, H-18], radius=8, fill=(20, 25, 36), outline=(90, 140, 210), width=2)
dr.text((44, by0+10), "VERIFIED PHYSICAL ROUTE (BOTH SUBJECTS):   [orange = P2: dark head, pale pants]    [cyan = P1: white knit cap, charcoal jacket, blue shirt]",
        fill=(220, 232, 255), font=font(13))

nodes = [
    (135, "PRE-01:40\n(Outside Video)", (130, 135, 150)),
    (360, "CAM1 Pillar\n01:40–01:48 (P2)", (255, 170, 60)),
    (595, "CAM7 Yard\n01:48:39 (P1+P2)", (90, 230, 140)),
    (845, "CAM3 Room (P1)\n+ CAM1 (P2)\n01:50–01:57", (255, 100, 100)),
    (1095, "CAM1 Empty\n~02:06:30–02:09", (200, 190, 130)),
    (1290, "CAM7 NORTH EXIT\n02:10:02–53 (P1)", (180, 140, 255)),
]
cy_n = by0 + 70
for idx, (nx, txt, ncol) in enumerate(nodes):
    dr.rounded_rectangle([nx-92, cy_n-32, nx+92, cy_n+32], radius=6, fill=(28, 34, 48), outline=ncol, width=2)
    lines_n = txt.count("\n") + 1
    dr.multiline_text((nx-80, cy_n - lines_n*8), txt, fill=ncol, font=font_reg(12), align="center")
    if idx < len(nodes)-1:
        nx2 = nodes[idx+1][0]
        dr.line([(nx+94, cy_n), (nx2-96, cy_n)], fill=(200, 220, 255), width=2)
        dr.polygon([(nx2-94, cy_n), (nx2-102, cy_n-5), (nx2-102, cy_n+5)], fill=(200, 220, 255))

out_sb = os.path.join(OUT, "FULL_3CAM_ENTRY_EXIT_PATH_STORYBOARD.png")
canvas.save(out_sb)
print(f"Saved {out_sb}")

# Copy key final deliverables to artifact directory for rich visual embedding
to_copy = [
    out_sb,
    os.path.join(OUT, "CAM1_PERSON2_01-50-28_RECONSTRUCTION.png"),
    os.path.join(OUT, "CAM1_PERSON2_01-47-22_RECONSTRUCTION.png"),
    os.path.join(OUT, "CAM7_BOTH_PEOPLE_01-48-39_RECONSTRUCTION.png"),
    os.path.join(OUT, "CAM7_PERSON1_01-49-21_RECONSTRUCTION.png"),
    os.path.join(OUT, "CAM7_PERSON1_EXIT_BAG_02-10-02_RECONSTRUCTION.png"),
    os.path.join(OUT, "CAM7_PERSON1_FRONTAL_02-10-34_RECONSTRUCTION.png"),
    os.path.join(PROJ, "cross_camera_analysis", "cam7_people_trace", "cam7_01-48-36_to_45_5fps_2person_zoom.png"),
    os.path.join(PROJ, "cross_camera_analysis", "cam7_people_trace", "cam7_02-09-50_to_02-11-10_1fps_exit_zoom.png"),
    os.path.join(PROJ, "cross_camera_analysis", "cam1_entry_exit", "cam1_pillar_during_cam3_attack_01-50-15_to_48.png"),
]
for src in to_copy:
    if os.path.exists(src):
        dst = os.path.join(ART, os.path.basename(src))
        shutil.copy2(src, dst)
        print(f"  Copied to artifacts: {os.path.basename(src)}")
if os.path.exists(c3_tmp):
    os.remove(c3_tmp)
print("STORYBOARD & ARTIFACT COPY COMPLETE!")
