import os, json, csv, hashlib, subprocess, time
from datetime import datetime, timezone

PROJ = "/home/antigravity/CCTV_FORENSIC_PROJECT"
ORIG = os.path.join(PROJ, "originals")
META = os.path.join(PROJ, "metadata", "all56_ffprobe")

items = json.load(open(os.path.join(PROJ, "metadata", "drive_folder_listing_full.json")))
missing = [x for x in items if not (os.path.exists(os.path.join(ORIG, x["name"])) and os.path.getsize(os.path.join(ORIG, x["name"])) == int(x["size"]))]
print(f"Remaining to download: {len(missing)}")

for i, item in enumerate(missing, 1):
    fn = item["name"]
    fid = item["id"]
    exp_size = int(item["size"])
    out_p = os.path.join(ORIG, fn)
    for attempt in range(4):
        p = subprocess.run(["gdrive", "readonly", "download", fid, "--out", out_p], capture_output=True, text=True)
        if p.returncode == 0 and os.path.exists(out_p) and os.path.getsize(out_p) == exp_size:
            os.chmod(out_p, 0o444)
            print(f"  [{i}/{len(missing)}] {fn} -> OK ({exp_size/1e6:.2f} MB)")
            break
        wait = 10 * (attempt + 1)
        print(f"  [{i}/{len(missing)}] {fn} attempt {attempt+1} retry in {wait}s: {p.stderr.strip()[:120]}")
        time.sleep(wait)
    time.sleep(2.0)

# Rebuild full 56-file manifest
rows = []
for item in items:
    fn = item["name"]
    fp = os.path.join(ORIG, fn)
    if not os.path.exists(fp): continue
    st = os.stat(fp)
    h = hashlib.sha256()
    with open(fp, "rb") as f:
        magic = f.read(4)
        h.update(magic)
        for chunk in iter(lambda: f.read(2*1024*1024), b""):
            h.update(chunk)
    meta_p = os.path.join(META, f"{fn}.ffprobe.json")
    if not os.path.exists(meta_p) or os.path.getsize(meta_p) < 20:
        ff_out = subprocess.run(["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", fp], capture_output=True, text=True)
        ffp = json.loads(ff_out.stdout) if ff_out.returncode == 0 and ff_out.stdout.strip() else {}
        with open(meta_p, "w") as f: json.dump(ffp, f, indent=2)
    else:
        ffp = json.load(open(meta_p))
    v = next((s for s in ffp.get("streams", []) if s.get("codec_type") == "video"), {})
    a = next((s for s in ffp.get("streams", []) if s.get("codec_type") == "audio"), {})
    dur = float(v.get("duration") or ffp.get("format", {}).get("duration") or 0)
    st_ts = float(v.get("start_time", 0) or 0)
    cam = fn.split("_")[0]
    seg = fn[len(cam)+1:-4]
    rows.append({
        "camera": cam, "segment": seg, "filename": fn, "drive_id": item["id"],
        "size_bytes": st.st_size, "sha256": h.hexdigest(), "magic_ascii": magic.decode("latin1"),
        "container": ffp.get("format", {}).get("format_name", ""),
        "video_codec": v.get("codec_name", ""), "profile": v.get("profile", ""),
        "width": v.get("width", ""), "height": v.get("height", ""),
        "fps": v.get("avg_frame_rate", ""), "has_b_frames": v.get("has_b_frames", ""),
        "duration_s": round(dur, 3), "start_epoch": v.get("start_time", ""),
        "start_utc_iso": datetime.fromtimestamp(st_ts, tz=timezone.utc).isoformat() if st_ts else "",
        "overall_bps": round(st.st_size * 8 / dur) if dur else 0,
        "audio_codec": a.get("codec_name", ""), "audio_sr": a.get("sample_rate", ""), "audio_ch": a.get("channels", ""),
    })

out_csv = os.path.join(ORIG, "ALL_56_FILE_MANIFEST.csv")
with open(out_csv, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
with open(os.path.join(PROJ, "manifests", "ALL_56_FILE_MANIFEST.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
print(f"FINAL MANIFEST COUNT: {len(rows)} / 56 files")
