# Pipeline منبع Dahua — 1080p25 H.265 ‏1024 kbps

بهینه برای فایل واقعی همین دوربین (Dahua DH-XVR5108HS-4KL-I3، کانال
`nahalestan`)، نه تصاویر آزمایشی باکیفیت. مشخصات قطعی:
`docs/SOURCE_SPECS_FA.md` و `config/source_profile.json`.
هیچ تنظیم DVR/دوربین تغییر نمی‌کند؛ هیچ هزینه و سرویس ابری پولی نیست.

## ابزارها

| ابزار | کار |
|---|---|
| `tools/probe_video.py` | FFprobe فایل واقعی: کدک، ابعاد، fps، مدت، تعداد فریم، بیت‌ریت متوسط از اندازهٔ پکت‌ها، GOP و فاصلهٔ فریم‌های کلیدی، بررسی CBR ثانیه‌ای، و diff با تنظیمات DVR |
| `tools/extract_frames.py` | استخراج فریم بدون پردازش، با نام و manifest شامل frame index، PTS مطلق، زمان نسبی، نوع تصویر و کلیدی‌بودن |
| `tools/face_quality.py` | رتبه‌بندی فریم بر اساس وضوح، تاری، اندازهٔ چهره، نور، زاویه (پروکسی) و پوشیدگی (پروکسی)؛ مؤلفهٔ نامعلوم حذف و وزن‌ها بازنرمال می‌شوند، صفر جعلی نمی‌گیرند |
| `tools/select_complementary.py` | انتخاب فریم‌های مکمل برای پردازش چندفریمی: کیفیت × تنوع زمانی/زاویه/وضوح، رد نزدیک‌تکراری‌ها، گزارش سازگاری زمانی |
| `tools/run_pipeline.py` | اجرای سرتاسری با سه لایهٔ مجزا: `00_raw`، `01_non_generative`، `02_generative` (خالی و AI-ESTIMATED) |

## اجرا

```bash
# گزارش مشخصات واقعی و تفاوت با تنظیم DVR
python3 pipeline/tools/probe_video.py /path/to/cam3.dav \
  --out-json pipeline/reports/probe.json --out-md pipeline/reports/probe.md

# پایپ‌لاین کامل روی یک بازه (ثانیهٔ نسبی از شروع فایل)
python3 pipeline/tools/run_pipeline.py /path/to/cam3.dav \
  --out pipeline/output/run1 --every 5 --start 92 --end 101 --select 8
```

`pipeline/output/` و `*.dav` در `.gitignore` هستند تا فریم چهره و فایل
خام وارد مخزن نشوند؛ فقط گزارش عددی و ابزارها کامیت می‌شوند.

وابستگی: `ffmpeg`/`ffprobe` در PATH؛ برای Face Quality و لایهٔ غیرمولد:
`opencv-python-headless` و `numpy`. در OpenCV ‏5 ‏Haar حذف شده است؛ بدون
آن ROI باید دستی (`--roi x,y,w,h`) داده شود یا `--whole-frame` با برچسب
صریح NOT_A_FACE استفاده شود و زاویه «نامعلوم» می‌ماند.

ROI خودکار با YuNet (مدل سبک تشخیص چهرهٔ OpenCV، ۲۳۲KB، بدون هزینه):
مدل `face_detection_yunet_2023mar.onnx` از opencv_zoo گرفته می‌شود
(sha256: `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`)
و با `--yunet-model <path>` به `face_quality.py` و `run_pipeline.py` داده
می‌شود؛ فایل مدل وارد مخزن نمی‌شود. روی ۴۶ فریم واقعی بازهٔ ۹۲ تا ۱۰۱
ثانیه: چهره فقط حدود ۳۵ تا ۵۵ پیکسل عرض دارد، با آستانهٔ ۰٫۳ و فیلتر
اندازه (رد باکس‌های غول‌پیکر دیوار/آسمان) در ۲۰ فریم از ۴۶ فریم پیدا شد؛
بقیه همچنان NOT_A_FACE می‌مانند و رتبه‌بندی کل‌فریم سند کیفیت چهره نیست.

## تست

```bash
python3 pipeline/tests/run_tests.py   # ۹ تست، ویدئوی مصنوعی H.265 هم‌مشخصات DVR
```

## گزارش‌ها

- `reports/probe_real_files.md` — اندازه‌گیری دو فایل خام `.dav` و یک کلیپ
- `docs/BITRATE_ASSESSMENT_FA.md` — آیا 1024 kbps جزئیات چهره را تخریب کرده؟
- `docs/METHOD_COMPARISON_FA.md` — CodeFormer / GFPGAN / غیرمولد روی همین منبع
