"""Stage 1 - SOURCE. Decode the raw clip once; index PTS, frame number, type and SHA256; export untouched frames.

s1_source.py CLIP OUT START_IDX END_IDX DENSE_START DENSE_END [EXTRA_IDX ...]
Every 5th frame (0.2 s) of [START, END] and every frame of [DENSE_START, DENSE_END] is written as PNG.
Colour: the YUV samples are read as BT.601 full range (the recorder writes full range although the clip is tagged tv).
"""
import csv, hashlib, json, subprocess, sys
from pathlib import Path
import cv2, numpy as np

W, H = 1920, 1080
clip, out = sys.argv[1], Path(sys.argv[2]) / "SOURCE"
a, b, da, db = map(int, sys.argv[3:7])
out.mkdir(parents=True, exist_ok=True)
sha = lambda x: hashlib.sha256(x).hexdigest()
before = sha(Path(clip).read_bytes())
pr = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "frame=pts,pts_time,pict_type", "-of", "json", clip]))["frames"]
want = set(range(a, b + 1, 5)) | set(range(da, db + 1)) | set(map(int, sys.argv[7:]))
p = subprocess.Popen(["ffmpeg", "-v", "error", "-threads", "3", "-i", clip, "-map", "0:v:0", "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"], stdout=subprocess.PIPE)
rows, n, keep = [], 0, {}
while len(d := p.stdout.read(W * H * 3 // 2)) == W * H * 3 // 2:
    r = dict(clip_index=n, h=sha(d), f="", ph="")
    f = np.frombuffer(d, np.uint8)
    if a - 25 <= n <= b:
        keep[n] = f
    if n in want:
        r["f"] = f"src_{n:03d}.png"
        y = f[: W * H].reshape(H, W).astype(np.float32)
        u, v = (cv2.resize(f[W * H + i * W * H // 4 :][: W * H // 4].reshape(H // 2, W // 2).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR) - 128 for i in (0, 1))
        bgr = np.clip(np.stack([y + 1.772 * u, y - 0.344136 * u - 0.714136 * v, y + 1.402 * v], -1), 0, 255).round().astype(np.uint8)
        cv2.imwrite(str(out / r["f"]), bgr, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        r["ph"] = sha((out / r["f"]).read_bytes())
    rows.append(r)
    n += 1
shown = [q for q in pr if float(q["pts_time"]) >= 0]
assert len(shown) == n, f"ffprobe {len(shown)} frames, decoder {n}"
assert all(int(x["pts"]) < int(y["pts"]) for x, y in zip(shown, shown[1:])), "PTS not increasing"
with open(out / "frames.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["clip_index", "pts", "pts_time_s", "pict_type", "sha256_yuv420p", "png", "sha256_png"])
    for r, q in zip(rows, shown):
        w.writerow([r["clip_index"], q["pts"], q["pts_time"], q["pict_type"], r["h"], r["f"], r["ph"]])
np.savez(out.parent / "yuv.npz", idx=np.array(sorted(keep)), y=np.stack([keep[k] for k in sorted(keep)])[:, : W * H].reshape(-1, H, W)[:, 660:960, 880:1200], c=np.stack([keep[k][W * H :].reshape(2, H // 2, W // 2)[:, 330:480, 440:600] for k in sorted(keep)]))
dt = np.diff([float(q["pts_time"]) for q in shown])
after = sha(Path(clip).read_bytes())
assert before == after
print(json.dumps(dict(clip_sha256=after, frames=n, exported=len(want), dt_min=float(dt.min()), dt_max=float(dt.max()), unique_hashes=len({r["h"] for r in rows}))))
