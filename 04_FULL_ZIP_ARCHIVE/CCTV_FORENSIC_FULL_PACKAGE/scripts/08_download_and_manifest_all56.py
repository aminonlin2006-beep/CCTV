import os, json, csv, hashlib, subprocess, concurrent.futures, time
from datetime import datetime, timezone

PROJ = "/home/antigravity/CCTV_FORENSIC_PROJECT"
ORIG = os.path.join(PROJ, "originals")
META = os.path.join(PROJ, "metadata", "all56_ffprobe")
os.makedirs(META, exist_ok=True)

# Refresh live folder listing
res = subprocess.run(["gdrive", "readonly", "ls", "1h2UCySBaoloog97YiHYhvHkjZUW3AFgS", "--max", "200", "--json"],
                     capture_output=True, text=True, check=True)
items = json.loads(res.stdout)
items = [x for x in items if x["name"].endswith(".dav")]
items.sort(key=lambda x: x["name"])
with open(os.path.join(PROJ, "metadata", "drive_folder_listing_full.json"), "w") as f:
    json.dump(items, f, indent=2)
print(f"Found {len(items)} .dav files in Drive folder.")

def download_one(item):
    fn = item["name"]
    fid = item["id"]
    exp_size = int(item.get("size", 0))
    out_p = os.path.join(ORIG, fn)
    if os.path.exists(out_p) and os.path.getsize(out_p) == exp_size:
        return (fn, "SKIPPED_EXISTS", exp_size)
    if os.path.exists(out_p):
        # Remove partial file only if size mismatch and writable
        try:
            os.chmod(out_p, 0o644)
            os.remove(out_p)
        except Exception as e:
            return (fn, f"ERROR_EXISTS_DIFF: {e}", os.path.getsize(out_p))
    t0 = time.time()
    p = subprocess.run(["gdrive", "readonly", "download", fid, "--out", out_p],
                       capture_output=True, text=True)
    if p.returncode != 0:
        return (fn, f"ERROR: {p.stderr.strip()[:200]}", 0)
    os.chmod(out_p, 0o444)
    got_size = os.path.getsize(out_p)
    return (fn, "OK" if got_size == exp_size else f"SIZE_MISMATCH({got_size}!={exp_size})", got_size)

t_start = time.time()
results = []
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
    for i, r in enumerate(ex.map(download_one, items), 1):
        results.append(r)
        if i % 8 == 0 or r[1] not in ("OK", "SKIPPED_EXISTS"):
            print(f"  [{i}/{len(items)}] {r[0]} -> {r[1]} ({r[2]/1e6:.2f} MB) [{time.time()-t_start:.1f}s]")

errs = [r for r in results if r[1] not in ("OK", "SKIPPED_EXISTS")]
print(f"Download complete in {time.time()-t_start:.1f}s. Errors: {len(errs)}")
if errs:
    print("ERRORS:", errs)

# Compute SHA-256 + ffprobe metadata for all 56 files
def inspect_one(item):
    fn = item["name"]
    fp = os.path.join(ORIG, fn)
    if not os.path.exists(fp):
        return None
    st = os.stat(fp)
    h = hashlib.sha256()
    with open(fp, "rb") as f:
        magic = f.read(4)
        h.update(magic)
        for chunk in iter(lambda: f.read(2*1024*1024), b""):
            h.update(chunk)
    sha256 = h.hexdigest()
    ff_out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", fp],
        capture_output=True, text=True
    )
    ffp = json.loads(ff_out.stdout) if ff_out.returncode == 0 and ff_out.stdout.strip() else {}
    with open(os.path.join(META, f"{fn}.ffprobe.json"), "w") as f:
        json.dump(ffp, f, indent=2)
    v = next((s for s in ffp.get("streams", []) if s.get("codec_type") == "video"), {})
    a = next((s for s in ffp.get("streams", []) if s.get("codec_type") == "audio"), {})
    dur = float(v.get("duration") or ffp.get("format", {}).get("duration") or 0)
    st_ts = float(v.get("start_time", 0) or 0)
    cam = fn.split("_")[0]
    seg = fn[len(cam)+1:-4]
    return {
        "camera": cam,
        "segment": seg,
        "filename": fn,
        "drive_id": item["id"],
        "size_bytes": st.st_size,
        "sha256": sha256,
        "magic_ascii": magic.decode("latin1"),
        "container": ffp.get("format", {}).get("format_name", ""),
        "video_codec": v.get("codec_name", ""),
        "profile": v.get("profile", ""),
        "width": v.get("width", ""),
        "height": v.get("height", ""),
        "fps": v.get("avg_frame_rate", ""),
        "has_b_frames": v.get("has_b_frames", ""),
        "duration_s": round(dur, 3),
        "start_epoch": v.get("start_time", ""),
        "start_utc_iso": datetime.fromtimestamp(st_ts, tz=timezone.utc).isoformat() if st_ts else "",
        "overall_bps": round(st.st_size * 8 / dur) if dur else 0,
        "audio_codec": a.get("codec_name", ""),
        "audio_sr": a.get("sample_rate", ""),
        "audio_ch": a.get("channels", ""),
    }

print("=== Inspecting SHA-256 + ffprobe for all 56 files ===")
rows = []
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    for r in ex.map(inspect_one, items):
        if r is not None:
            rows.append(r)

out_csv = os.path.join(ORIG, "ALL_56_FILE_MANIFEST.csv")
with open(out_csv, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
with open(os.path.join(PROJ, "manifests", "ALL_56_FILE_MANIFEST.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print(f"Manifest written: {out_csv} ({len(rows)} files)")

# Quick summary per camera
import pandas as pd
df = pd.DataFrame(rows)
print("\n=== PER-CAMERA SUMMARY ===")
print(df.groupby("camera").agg(
    files=("filename", "count"),
    total_mb=("size_bytes", lambda s: round(s.sum()/1e6, 2)),
    codecs=("video_codec", lambda s: ",".join(sorted(set(s)))),
    resolutions=("width", lambda s: ",".join(sorted(set(str(x) for x in s)))),
    dur_total_s=("duration_s", "sum"),
    audio=("audio_codec", lambda s: ",".join(sorted(set(s)))),
    min_start=("start_utc_iso", "min"),
    max_start=("start_utc_iso", "max"),
).to_string())
