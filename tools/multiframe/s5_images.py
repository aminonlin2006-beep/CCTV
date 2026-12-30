"""Stage 5 - pictures. Same crop, same display gain for every version; only the burned-in label differs.

s5_images.py OUT"""
import hashlib, csv, sys
from pathlib import Path
import cv2, numpy as np

out = Path(sys.argv[1])
z, g = np.load(out / "MULTI_FRAME" / "fused.npz"), np.load(out / "NON_GENERATIVE" / "luma.npz")
N, S = 104, 8
O = {"M": (967, 745), "L": (962, 745), "P": (968, 735)}
T = {"M": "01:56:37", "L": "01:56:36", "P": "01:56:34"}
GAIN = np.array([1.25, 1.0, 0.72]) * 1.4  # display only, RGB
GREEN, RED = (0, 110, 0), (0, 0, 200)


def show(n, y, u, v, crop=True):
    x0, y0 = O[n]
    if crop:
        y, u, v = (q[y0 - 660 :, x0 - 880 :][:N, :N] for q in (y, u, v))
    x = np.stack([y + 1.402 * v, y - 0.344136 * u - 0.714136 * v, y + 1.772 * u], -1) * GAIN
    x = np.clip(cv2.resize(np.float32(x), None, fx=S if crop else 3, fy=S if crop else 3, interpolation=cv2.INTER_CUBIC), 0, 255)
    return x[..., ::-1].round().astype(np.uint8)


def label(i, t, c):
    i = cv2.copyMakeBorder(i, 0, 52, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.putText(i, t, (12, i.shape[0] - 16), 0, 0.72, c, 2, cv2.LINE_AA)
    return i


rows = []
def save(rel, i, src, frames):
    cv2.imwrite(str(out / rel), i)
    rows.append([rel, src, frames, hashlib.sha256((out / rel).read_bytes()).hexdigest()])


final = {}
for n in "MLP":
    ref = {"M": 186, "L": 176, "P": 103}[n]
    y, u, v = z[f"{n}_y"], z[f"{n}_u1"], z[f"{n}_v1"]
    a = label(show(n, y, u, v), f"SOURCE frame {ref} {T[n]}", GREEN)
    save(f"SOURCE/view_{n}.png", a, "SOURCE-OBSERVED, display gain only", ref)
    save(f"SOURCE/wide_{n}.png", label(show(n, y, u, v, False), f"SOURCE frame {ref} {T[n]}", GREEN), "SOURCE-OBSERVED, display gain only", ref)
    M = {}
    for k in [k for k in g.files if k.startswith(n + "__")]:
        M[k[3:]] = label(show(n, g[k], u, v), f"{k[3:]} {T[n]}", GREEN)
        if "raw" not in k:
            save(f"NON_GENERATIVE/{n}_{k[3:]}.png", M[k[3:]], "PROCESSING-RECOVERED (one frame)", ref)
    fr = z[f"{n}_frames"].tolist()
    if len(fr) >= 3:
        m = cv2.GaussianBlur(np.float32(z[f"{n}_mask"] > 0), (0, 0), 2)
        mix = lambda p, q: p * m + q * (1 - m)
        f = label(show(n, mix(z[f"{n}_flow"], y), mix(z[f"{n}_u"], u), mix(z[f"{n}_v"], v)), f"MULTI_FRAME {len(fr)} frames {T[n]}", GREEN)
        save(f"MULTI_FRAME/{n}_fused.png", f, "PROCESSING-RECOVERED; outside provenance mask = reference frame only", " ".join(map(str, fr)))
        cv2.imwrite(str(out / f"MULTI_FRAME/{n}_provenance_mask.png"), (m * 255).astype(np.uint8))
    else:
        f = label(np.full((N * S, N * S, 3), 235, np.uint8), "MULTI_FRAME: NOT MADE (no matching frame)", (90, 90, 90))
    E = {}
    for p in sorted((out / "MODEL_ESTIMATE").glob(f"{n}__*.npy")):
        x = np.clip(np.load(p).astype(np.float32) * GAIN, 0, 1)[..., ::-1]
        k = p.stem[3:]
        E[k] = label((x * 255).round().astype(np.uint8), f"MODEL ESTIMATE {k} - NOT EVIDENCE", RED)
        save(f"MODEL_ESTIMATE/{n}_{k}.png", E[k], "MODEL-ESTIMATED", ref)
    final[n] = np.hstack([a, M["04_deconvolution_camera_response"], f, E["RealESRGAN_x4plus"]])
    ms = [v for k, v in M.items()] + [np.full_like(a, 255)]
    cv2.imwrite(str(out / f"compare_methods_{n}.png"), cv2.resize(np.vstack([np.hstack(ms[:4]), np.hstack(ms[4:8])]), None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA))
    cv2.imwrite(str(out / f"compare_models_{n}.png"), cv2.resize(np.hstack([a, *E.values()]), None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA))
cv2.imwrite(str(out / "four_versions.png"), cv2.resize(np.vstack([final[n] for n in "MLP"]), None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA))
with open(out / "outputs.csv", "w", newline="") as fh:
    csv.writer(fh).writerows([["file", "label", "frames", "sha256"], *rows])
print(len(rows), "images")
