"""Stage 2 - alignment (ECC, and ECC followed by DIS optical flow), frame rejection, held-out test, per-region best frame.

s2_align.py OUT      needs OUT/yuv.npz from s1_source.py. Writes OUT/MULTI_FRAME/{align.csv,roi.csv,regions.csv,heldout.csv,fused.npz}
"""
import csv, json, sys
from pathlib import Path
import cv2, numpy as np

X0, Y0 = 880, 660
G = lambda a, s: cv2.GaussianBlur(np.asarray(a, np.float32), (0, 0), s)


def ecc(t, m, mask, mode=cv2.MOTION_AFFINE, M=None):
    """2x3 warp from reference to moving coordinates, and the correlation. None when it does not converge."""
    try:
        c, M = cv2.findTransformECC(G(t, 0.8), G(m, 0.8), np.eye(2, 3, dtype=np.float32) if M is None else M.copy(), mode, (3, 80, 1e-5), mask, 3)
        return float(c), M
    except cv2.error:
        return 0.0, None


def warp(a, M):
    return cv2.warpAffine(a, M, a.shape[1::-1], flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)


def flow_refine(t, a, limit=1.5):
    """Residual DIS flow after ECC, smoothed and limited so that it cannot invent shape."""
    u8 = lambda q: np.clip(G(q, 0.8), 0, 255).astype(np.uint8)
    d = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    d.setFinestScale(0)
    f = G(d.calc(u8(t), u8(a), None), 3.0)
    f = np.clip(f, -limit, limit)
    y, x = np.mgrid[: t.shape[0], : t.shape[1]].astype(np.float32)
    return cv2.remap(a, x + f[..., 0], y + f[..., 1], cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT), f


band = lambda a: G(a, 0.7) - G(a, 3.0)


def ncc(a, b, m):
    a, b = a[m] - a[m].mean(), b[m] - b[m].mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-9))


def rms(a, b, m):
    d = (a - b)[m]
    return float(np.sqrt(np.mean((d - d.mean()) ** 2)))


def main(out):
    out = Path(out)
    dst = out / "MULTI_FRAME"
    dst.mkdir(exist_ok=True)
    z = np.load(out / "yuv.npz")
    ix = {int(k): i for i, k in enumerate(z["idx"])}
    Y = lambda k: z["y"][ix[k]].astype(np.float32)
    C = lambda k: [cv2.resize(c.astype(np.float32), (320, 300)) - 128 for c in z["c"][ix[k]]]
    W = json.loads((Path(__file__).parent / "windows.json").read_text())
    al, ro, re, ho, save = [], [], [], [], {}
    for n in "MLP":
        w = W[n]
        ref = w["ref"]
        mask = np.zeros((300, 320), np.uint8)
        cv2.fillPoly(mask, [np.int32(np.array(w["head"]) - [X0, Y0])], 255)
        m, t = mask > 0, Y(ref)
        core = cv2.erode(mask, np.ones((11, 11), np.uint8)) > 0  # head without its border, where the wall behind moves differently
        E, F, CC = {ref: t}, {ref: t}, {ref: C(ref)}
        MM = {ref: np.eye(2, 3, dtype=np.float32)}
        info = {ref: (1.0, 0.0, 0.0, 0.0, "reference")}
        for step in (1, -1):
            M, k = np.eye(2, 3, dtype=np.float32), ref + step
            while w["range"][0] <= k <= w["range"][1]:
                c, M2 = ecc(t, Y(k), mask, M=M)
                if M2 is None:
                    info[k] = (0, 0, 0, 0, "rejected: ECC did not converge")
                    k += step
                    continue
                M = M2
                cen = m.nonzero()
                p = np.array([cen[1].mean(), cen[0].mean(), 1], np.float32)
                move = float(np.linalg.norm(M @ p - p[:2]))
                rot = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
                e = warp(Y(k), M)
                f, fl = flow_refine(t, e)
                res = float(np.percentile(np.linalg.norm(fl, axis=-1)[core], 95))
                why = "used"
                if str(k) in w["hand_reject"]:
                    why = "rejected: " + w["hand_reject"][str(k)]
                elif c < 0.975:
                    why = "rejected: ECC correlation < 0.975 (pose or blur changed)"
                elif abs(rot) > 6:
                    why = "rejected: head rotated more than 6 deg"
                elif res > 1.2:
                    why = "rejected: non-rigid residual motion > 1.2 px"
                info[k] = (c, move, rot, res, why)
                MM[k] = M.copy()
                if why == "used":
                    E[k], F[k], CC[k] = e, f, [warp(q, M) for q in C(k)]
                k += step
        ks = sorted(E)
        for k in sorted(info):
            al.append([n, k, k + 845, *(round(q, 3) for q in info[k][:4]), info[k][4]])
        # held-out: predict a frame from used frames at least 3 away; compared with the best single such frame
        for k in ks:
            far = [j for j in ks if abs(j - k) >= 3]
            if len(far) < 3:
                continue
            one = min(rms(E[j], E[k], m) for j in far)
            near = rms(E[min(far, key=lambda j: abs(j - k))], E[k], m)
            ho.append([n, k, len(far), round(one, 2), round(near, 2), round(rms(np.mean([E[j] for j in far], 0), E[k], m), 2), round(rms(np.mean([F[j] for j in far], 0), F[k], m), 2), round(rms(F[min(far, key=lambda j: abs(j - k))], F[k], m), 2)])
        for r, (x0, y0, x1, y1, vis) in w["roi"].items():
            s = np.s_[y0 - Y0 : y1 - Y0, x0 - X0 : x1 - X0]
            b = np.zeros_like(m)
            b[s] = True
            best = []
            for k in ks:
                far = [j for j in ks if abs(j - k) >= 2]
                M = MM[k]
                q = np.array([[x0 - X0, y0 - Y0, 1], [x1 - X0, y1 - Y0, 1]], np.float32) @ M.T + [X0, Y0]
                conf = ncc(band(E[k]), band(np.mean([E[j] for j in far], 0)), b) if len(far) >= 2 else float("nan")
                det = float(band(E[k])[b].std())
                ro.append([n, k, r, *q.round(1).ravel().tolist(), vis, round(info[k][0], 3), round(conf, 3)])
                best.append((conf * det if conf == conf else -1, k, conf, det))
            best.sort(reverse=True)
            sc, k, conf, det = best[0]
            grade = "none (occluded)" if vis == "occluded" else "high" if conf > 0.9 and vis == "open" else "medium" if conf > 0.75 else "low"
            re.append([n, r, vis, k, round(conf, 3), round(det, 1), grade])
        save |= {f"{n}_ecc": np.mean([E[k] for k in ks], 0), f"{n}_flow": np.mean([F[k] for k in ks], 0), f"{n}_u": np.mean([CC[k][0] for k in ks], 0), f"{n}_v": np.mean([CC[k][1] for k in ks], 0), f"{n}_y": t, f"{n}_u1": C(ref)[0], f"{n}_v1": C(ref)[1], f"{n}_sd": np.std([E[k] for k in ks], 0), f"{n}_mask": mask, f"{n}_frames": np.array(ks)}
        h = np.array([q[3:] for q in ho if q[0] == n], float)
        print(n, "used", ks, "| rejected", sum("rejected" in v[4] for v in info.values()), "| held-out rms: best single (chosen afterwards) %.2f, nearest single %.2f, ECC mean %.2f, ECC+flow %.2f (nearest single after flow %.2f)" % tuple(np.median(h, 0)) if len(h) else "| too few frames for held-out", "| ECC mean better than nearest %d/%d, than best %d/%d; flow mean better than nearest after flow %d/%d" % ((h[:, 2] < h[:, 1]).sum(), len(h), (h[:, 2] < h[:, 0]).sum(), len(h), (h[:, 3] < h[:, 4]).sum(), len(h)) if len(h) else "")
    for f, head, rows in (("align.csv", ["window", "clip_index", "dav_segment_frame", "ecc", "shift_px", "rotation_deg", "residual_flow_p95_px", "decision"], al), ("roi.csv", ["window", "clip_index", "roi", "x0", "y0", "x1", "y1", "visibility_in_ref", "ecc", "detail_agreement"], ro), ("regions.csv", ["window", "roi", "visibility", "best_frame", "agreement_with_other_frames", "detail_sd", "confidence"], re), ("heldout.csv", ["window", "frame", "n_other", "best_single_rms", "nearest_single_rms", "ecc_mean_rms", "ecc_flow_rms", "nearest_single_flow_rms"], ho)):
        with open(dst / f, "w", newline="") as fh:
            csv.writer(fh).writerows([head, *rows])
    np.savez(dst / "fused.npz", **save)


if __name__ == "__main__":
    main(sys.argv[1])
