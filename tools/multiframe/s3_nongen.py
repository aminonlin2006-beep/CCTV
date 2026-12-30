"""Stage 3 - NON_GENERATIVE. Each classical method alone, applied to the untouched reference luminance.

s3_nongen.py OUT WIENER_NPZ [TWIN_NPZ]
TWIN_NPZ: simulated CAM3 views of 35 public profile photos with known truth (benchmarks/simulation/test.py). Prints the error of every method against that truth.
"""
import csv, sys
from pathlib import Path
import cv2, numpy as np

G = lambda a, s: cv2.GaussianBlur(np.asarray(a, np.float32), (0, 0), s)
U8 = lambda a: np.clip(a, 0, 255).round().astype(np.uint8)


def wiener(y, cen, H):
    p = 40
    q = cv2.copyMakeBorder(np.float32(y), p, p, p, p, cv2.BORDER_REFLECT)
    fy, fx = np.meshgrid(*[np.fft.fftfreq(n) * 2 * np.pi for n in q.shape], indexing="ij")
    h = np.minimum(np.interp(np.hypot(fx, fy), cen, H) / H[:2].max(), 1)
    return np.real(np.fft.ifft2(np.fft.fft2(q) * h)).astype(np.float32)[p:-p, p:-p]


def rl(y, sigma=0.72, it=8):
    """Richardson-Lucy. The PSF is assumed (optical part of the measured response), so this stays an experiment."""
    y = np.maximum(np.float32(y), 1)
    x = y.copy()
    for _ in range(it):
        x *= G(y / np.maximum(G(x, sigma), 1), sigma)
    return np.clip(x, 0, 255)


def unsharp(y):
    return np.clip(np.float32(y) + 0.8 * (np.float32(y) - G(y, 1.0)), 0, 255)


def dehaze(y, omega=0.7, r=15):
    """Dark-channel style veil removal on luminance."""
    y = np.float32(y)
    A = np.percentile(y, 99.5)
    t = 1 - omega * G(cv2.erode(y, np.ones((r, r), np.uint8)), r) / A
    return np.clip((y - A) / np.maximum(t, 0.3) + A, 0, 255)


def methods(cen, H):
    return {
        "00_raw": lambda y: np.float32(y),
        "01_denoise_nlm": lambda y: np.float32(cv2.fastNlMeansDenoising(U8(y), None, 5, 5, 15)),
        "02_deblur_unsharp": unsharp,
        "03_deconvolution_rl": rl,
        "04_deconvolution_camera_response": lambda y: wiener(y, cen, H),
        "05_dehaze": dehaze,
        "06_clahe": lambda y: np.float32(cv2.createCLAHE(2.0, (4, 4)).apply(U8(y))),
    }


def main(out, wn, twin=None):
    out = Path(out)
    W = np.load(wn)
    M = methods(W["cen"], W["H"])
    score = {}
    if twin:
        t = np.load(twin)
        n = t["Tn"].shape[-1]
        m = np.zeros((n, n), bool)
        c = n // 2
        m[c - 18 : c + 23, c - 13 : c + 15] = True
        for k, f in M.items():
            e = []
            for x, T in zip(t["si"], t["Tn"]):
                q = f(x)[m]
                a, b = np.polyfit(q, T[m], 1)  # brightness and contrast changes are not errors of detail
                e.append((np.sqrt(np.mean((q - q.mean() - T[m] + T[m].mean()) ** 2)), np.sqrt(np.mean((a * q + b - T[m]) ** 2)), np.corrcoef(q, T[m])[0, 1]))
            score[k] = np.array(e)
        r = score["00_raw"]
        dst = out / "NON_GENERATIVE"
        dst.mkdir(exist_ok=True)
        with open(dst / "method_scores_on_known_faces.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["method", "rms_error", "rms_error_after_best_gain", "better_than_raw_after_gain", "n"])
            for k, e in score.items():
                row = [k, round(float(np.median(e[:, 0])), 2), round(float(np.median(e[:, 1])), 2), int((e[:, 1] < r[:, 1]).sum()), len(e)]
                w.writerow(row)
                print(*row)
    z = np.load(out / "MULTI_FRAME" / "fused.npz")
    np.savez(out / "NON_GENERATIVE" / "luma.npz", **{f"{n}__{k}": f(z[f"{n}_y"]) for n in "MLP" for k, f in M.items()})


if __name__ == "__main__":
    main(*sys.argv[1:])
