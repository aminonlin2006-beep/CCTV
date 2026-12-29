# %% [markdown]
# # بازسازی تخمینی چهره از فیلم انبار
# خروجی این دفترچه **حدس مدل** است و هویت کسی را ثابت نمی‌کند.
#
# ۱. از ستون کناری `Accelerator = GPU T4 x2` و `Internet = On`
# ۲. فایل `generator_input.png` را با Add Input ← Upload به‌صورت **Private** اضافه کنید
# ۳. Run All

# %%
import importlib.util, subprocess, sys
need = [p for p in ("diffusers", "transformers", "accelerate", "safetensors", "cv2") if importlib.util.find_spec(p) is None]
if need:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *["opencv-python-headless" if p == "cv2" else p for p in need]])

# %%
import csv, gc, glob, os, zipfile
from pathlib import Path
import cv2, numpy as np, torch
from PIL import Image
from diffusers import AutoencoderKL, ControlNetModel, StableDiffusionXLControlNetImg2ImgPipeline

BASE = os.environ.get("CCTV_BASE", "stabilityai/stable-diffusion-xl-base-1.0")
CONTROL = os.environ.get("CCTV_CONTROL", "xinsir/controlnet-tile-sdxl-1.0")
VAE = os.environ.get("CCTV_VAE", "madebyollin/sdxl-vae-fp16-fix")
SEEDS = [11, 22, 33, 44, 55, 66]
STRENGTH = float(os.environ.get("CCTV_STRENGTH", 0.35))  # بالاتر = تغییر بیشتر چهره
STEPS = int(os.environ.get("CCTV_STEPS", 30))
PX = 1024 / 97.5  # اندازه یک پیکسل فیلم در تصویر ورودی
# CLIP فقط ۷۷ توکن می‌خواند
PROMPT = ("photo of an adult in strict side profile facing right, light soft cap pulled low, short dark sideburn, "
          "hand in front of mouth holding a thin rod, dark jacket, concrete block wall, soft frontal light, natural skin, sharp focus")
NEGATIVE = ("frontal face, glasses, teeth, open mouth, full beard, jewellery, tattoo, scar, beautified, extra fingers, "
            "cartoon, painting, oversharpened, halo, text")

found = sorted(glob.glob("/kaggle/input/**/generator_input.png", recursive=True)) + glob.glob("generator_input.png")
if not found:
    raise FileNotFoundError("generator_input.png پیدا نشد؛ آن را با Add Input اضافه کنید.")
OUT = Path("/kaggle/working/out" if Path("/kaggle/working").is_dir() else "out")
OUT.mkdir(parents=True, exist_ok=True)
src = Image.open(found[0]).convert("RGB")
if src.size != (1024, 1024):
    raise ValueError(f"اندازه ورودی باید 1024x1024 باشد، ولی {src.size} است؛ فایل اصلی را بدون تغییر آپلود کنید.")
film = np.asarray(src, np.float32) / 255
cuda = torch.cuda.is_available()
if not cuda and "CCTV_BASE" not in os.environ:
    raise RuntimeError("کارت گرافیک روشن نیست: Accelerator = GPU T4 x2")
print("input", found[0], "| GPU", torch.cuda.get_device_name(0) if cuda else "none")

# %%
dt = torch.float16 if cuda else torch.float32
kw = {"variant": "fp16"} if cuda else {}
pipe = StableDiffusionXLControlNetImg2ImgPipeline.from_pretrained(
    BASE, controlnet=ControlNetModel.from_pretrained(CONTROL, torch_dtype=dt),
    vae=AutoencoderKL.from_pretrained(VAE, torch_dtype=dt), torch_dtype=dt, **kw)
for name, text in (("prompt", PROMPT), ("negative", NEGATIVE)):
    n = len(pipe.tokenizer(text).input_ids)
    print(name, "tokens", n, "of 77")
    if n > 77 and "CCTV_BASE" not in os.environ:
        raise ValueError(f"{name} بریده می‌شود؛ کوتاهش کنید")
if cuda:
    pipe.enable_model_cpu_offload()
pipe.vae.enable_tiling()

# %%
blur = lambda a, s: cv2.GaussianBlur(a, (0, 0), s)


def constrain(x):
    """جزئیات درشت از فیلم، فقط جزئیات ریز از مدل"""
    return np.clip(x + blur(film, PX) - blur(x, PX), 0, 1)


def label(x, text, color):
    q = (np.clip(x, 0, 1) * 255).round().astype(np.uint8).copy()
    q = cv2.copyMakeBorder(q, 0, 60, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.putText(q, text, (16, q.shape[0] - 18), 0, 0.95, color, 2, 16)
    return q


def difference(x):
    """اختلاف با فیلم در مقیاس پیکسل فیلم، سطح خاکستری ۰ تا ۲۵۵"""
    return np.abs(blur(x, PX) - blur(film, PX)).mean(-1) * 255


RED, GREEN = (200, 0, 0), (0, 110, 0)
free, fixed, rows = [], [], []
for s in SEEDS:
    r = pipe(prompt=PROMPT, negative_prompt=NEGATIVE, image=src, control_image=src, width=1024, height=1024,
             strength=STRENGTH, num_inference_steps=STEPS, guidance_scale=5.0, controlnet_conditioning_scale=0.8,
             generator=torch.Generator("cpu").manual_seed(s)).images[0].resize((1024, 1024))
    x = np.asarray(r.convert("RGB"), np.float32) / 255
    if x.max() < 0.02 or not np.isfinite(x).all():
        raise RuntimeError(f"seed {s}: خروجی سیاه یا خراب است")
    c = constrain(x)
    free.append(x)
    fixed.append(c)
    rows.append((s, round(float(difference(x).mean()), 2), round(float(np.percentile(difference(x), 99)), 1), round(float(difference(c).mean()), 2)))
    Image.fromarray(label(c, f"MODEL ESTIMATE seed {s} - NOT EVIDENCE", RED)).save(OUT / f"seed_{s}.png")
    print("seed %d | difference from film: mean %.2f, worst 1%% %.1f | after film constraint %.2f" % rows[-1])

# %%
F = np.stack(fixed)
spread = blur(F.std(0).mean(-1).astype(np.float32) * 255, 3)  # اختلاف بین seedها: زیاد = ساخته مدل
drift = np.max([difference(x) for x in free], 0)  # جایی که مدل آزاد از فیلم دور شده
heat = lambda m, top: cv2.applyColorMap((np.clip(m / top, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[..., ::-1].astype(np.float32) / 255
cells = [label(film, "REAL PIXELS", GREEN)]
cells += [label(c, f"MODEL seed {s} - NOT EVIDENCE", RED) for s, c in zip(SEEDS, fixed)]
cells += [label(heat(spread, 15), "BRIGHT = SEEDS DISAGREE (0-15)", RED), label(heat(drift, 15), "BRIGHT = DEPARTS FROM FILM (0-15)", RED)]
sheet = np.vstack([np.hstack(cells[i:i + 3]) for i in range(0, 9, 3)])
Image.fromarray(sheet).save(OUT / "comparison.png")
with open(OUT / "scores.csv", "w", newline="") as f:
    csv.writer(f).writerows([("seed", "film_diff_mean", "film_diff_p99", "film_diff_after_constraint"), *rows])
with zipfile.ZipFile(OUT.parent / "results.zip", "w") as z:
    for p in sorted(OUT.iterdir()):
        z.write(p, p.name)
print("ready:", OUT.parent / "results.zip")
try:
    display(Image.fromarray(sheet).resize((1200, 1200 * sheet.shape[0] // sheet.shape[1])))
except NameError:
    pass
