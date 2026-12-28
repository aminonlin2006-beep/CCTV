# راهنمای اجرای Pipeline

## نصب
```bash
python3 -m venv ~/cctv-venv && source ~/cctv-venv/bin/activate
pip install -r requirements.txt          # هسته، مدل‌ها، آشکارسازها و تست
pip install --no-deps facexlib==0.3.0    # فقط برای RetinaFace
export CCTV_WEIGHTS=~/weights
python -m cctv_pipeline fetch-weights retinaface SCUNet_psnr SwinIR_psnr_x4
python -m cctv_pipeline doctor
```
برای سرور GPU همه این‌ها در یک فرمان است: `bash tools/gpu_setup.sh` (جزئیات در [GPU_FA.md](GPU_FA.md)).

## اجرا با یک فرمان
```bash
python -m cctv_pipeline run VIDEO.dav --config configs/default.yaml --out runs/cam3
```
- ورودی می‌تواند پوشه باشد. هر ویدئو جدا پردازش می‌شود و خرابی یک فایل بقیه را متوقف نمی‌کند (`batch.json`).
- پوشه خروجیِ پر رد می‌شود؛ هیچ نتیجه‌ای بازنویسی نمی‌شود.
- اگر آشکارساز چهره را پیدا نکرد ولی خودتان می‌بینید: `--roi frame,x,y,w,h`.
- برای فایل بلند، بازه بدهید: `--start 926 --end 966`. شماره فریم از صفر و به ترتیب پخش است.

| فرمان | کار |
|---|---|
| `probe FILE` | مشخصات واقعی فایل |
| `extract FILE --frames 100-120,250 --out DIR` | استخراج فریم؛ `0-500:25` یعنی هر ۲۵ فریم |
| `doctor` | بررسی FFmpeg، GPU و وزن‌ها |
| `fetch-weights NAME` | دانلود وزن با کنترل checksum |
| `bench` | زمان و VRAM واقعی مدل‌ها روی همین ماشین |

## مراحل
```
ویدئو → probe → شاخص‌های فشرده‌سازی → آشکارسازی یا ROI → ردیابی سر → رتبه‌بندی فریم
      → A: کپی بیت‌به‌بیت  → نور از صحنه خالی → B: نمای ساده، SCUNet، SwinIR، چندفریمی
                                              → C: مدل‌های مولد (پیش‌فرض خاموش)
      → manifest.json + REPORT.md
```
| ماژول | وظیفه |
|---|---|
| `probe.py` | کدک، بیت‌ریت واقعی، GOP، زمان فریم‌ها، CFR/VFR، QP از هدر HEVC |
| `frames.py` | دسترسی دقیق به صفحه‌های Y/U/V، شناسه، کپی FFV1 که پس از نوشتن با منبع مقایسه می‌شود |
| `artifacts.py` | blocking، ringing، نوسان جزئیات بین I و P |
| `detect.py` | YuNet، SCRFD، RetinaFace |
| `track.py` | ردیابی زیرپیکسلی سر |
| `scene.py` | صحنه خالی: ثبات دوربین، میدان نور دیوار، ماسک تغییر، آزمون سایه |
| `quality.py` | معیارهای کیفیت و رتبه‌بندی |
| `models.py`, `registry.py` | اجرای مدل روی CPU یا GPU، نصف کردن خودکار batch و tile هنگام کمبود حافظه |
| `multiframe.py` | ادغام فقط با آزمون فریم کنارگذاشته‌شده |
| `metrics.py` | PSNR، SSIM، LPIPS (اختیاری)، جابه‌جایی هندسی |

## خروجی
```
runs/NAME/
  A_original_evidence/            frames_raw_ffv1.mkv, frames_png/, frames.csv
  B_non_generative_enhancement/   هر PNG یک JSON هم‌نام دارد
  C_generative_restoration/       نوار AI-GENERATED زیر تصویر
  reports/                        probe, compression, color, ranking, scene, multiframe
  manifest.json  REPORT.md        (در صورت خطا: FAILED.json)
```
شناسه فریم: ۸ رقم اول SHA-256 فایل + شماره فریم، مثل `f769a603_f000947`.

## چهره را کجا و چطور انتخاب می‌کند
امتیاز، میانگین هندسی وزن‌دار این‌هاست: دیده‌شدن اجزا، اندازه، نوردهی، کنتراست، وضوح، حرکت، اطمینان آشکارساز و زاویه. وضوح سقف دارد، پس نویز یا لبه تیز به‌تنهایی فریمی را برنده نمی‌کند. ستون `unknown` می‌گوید کدام معیار سنجیده نشده است.

**مشاهده انسان بر حدس خودکار مقدم است.** با `face.annotations` یک CSV بدهید (نمونه: `configs/cam3_0155_annotations.csv`).

## صحنه خالی
مؤثرترین مرحله روی CAM3 همین بود. بازه‌ای بدون شخص و چندضلعی روی دیوار خنثی بدهید (نمونه: `configs/cam3_0155.yaml`). اگر دوربین بیش از ۲ پیکسل جابه‌جا شده باشد، مرحله کنار گذاشته و دلیل ثبت می‌شود.

## تست
```bash
python -m pytest -q
```
تست‌ها ویدئوی H.265 مصنوعی با حرکت معلوم می‌سازند. تست‌های وابسته به وزن مدل، اگر وزن نباشد رد می‌شوند (skipped).
