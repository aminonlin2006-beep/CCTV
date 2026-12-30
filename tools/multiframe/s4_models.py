"""Stage 4 - MODEL_ESTIMATE. Each model alone on the untouched reference crop; never mixed with real pixels.

s4_models.py OUT MODEL
"""
import sys, time, json
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cctv_pipeline.models import FFHQ, Restorer, face_input

out, name = Path(sys.argv[1]), sys.argv[2]
dst = out / "MODEL_ESTIMATE"
dst.mkdir(exist_ok=True)
z = np.load(out / "MULTI_FRAME" / "fused.npz")
N, S = 104, 8
# crop origin and five landmarks (two eyes, nose, two mouth corners) in full-frame pixels, read by eye; hidden ones are guesses
V = {"M": ((967, 745), [[1040, 803], [1044, 804], [1048, 813], [1040, 823], [1041, 824]]), "L": ((962, 745), [[1036, 799], [1040, 800], [1043, 810], [1036, 818], [1037, 819]]), "P": ((968, 735), [[1040, 789], [1044, 790], [1053, 799], [1044, 808], [1045, 809]])}
r = Restorer(name, dict(threads=2, device="cpu", half=False, batch=1, tile=256), codeformer_w=0.8)
for n, ((x0, y0), lm) in V.items():
    t0 = time.time()
    y, u, v = (z[f"{n}_{k}"][y0 - 660 :, x0 - 880 :][:N, :N] for k in ("y", "u1", "v1"))
    x = np.clip(np.stack([y + 1.402 * v, y - 0.344136 * u - 0.714136 * v, y + 1.772 * u], -1) / 255, 0, 1).astype(np.float32)
    if r.face:
        p = np.float32(lm) - [x0, y0]
        img, how, _ = face_input(x, p)
        M, _ = cv2.estimateAffinePartial2D(np.float32((p + 0.5) * S - 0.5), FFHQ, method=cv2.LMEDS)
        o = cv2.warpAffine(np.float32(r([img])[0]), M, (N * S, N * S), flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=(0.8, 0.8, 0.8))
    else:
        how, o = "whole crop", cv2.resize(np.float32(r([x])[0]), (N * S, N * S), interpolation=cv2.INTER_CUBIC)
    np.save(dst / f"{n}__{name}.npy", np.clip(o, 0, 1).astype(np.float16))
    print(json.dumps(dict(model=name, window=n, input=how, seconds=round(time.time() - t0, 1))))
