# CCTV — کپی کامل پوشه `CCTV_FORENSIC_RESULTS_2026-12-23`

این مخزن نسخه پشتیبان پوشه **`CCTV_FORENSIC_RESULTS_2026-12-23`** در گوگل درایو و زیرمجموعه‌های آن است.

> **دستورالعمل عامل‌های هوش مصنوعی:** پیش از هر تحلیل یا تغییر، فایل [`AGENTS.md`](AGENTS.md)، [پروتکل سرتاسری بازسازی](MODEL_GUIDANCE/END_TO_END_RECONSTRUCTION_PROTOCOL_FA.md) و [راهنمای فارسی کار مدل‌ها](MODEL_GUIDANCE/AI_MODEL_WORKING_RULES_FA.md) را بخوانید. هر مدل باید مستقلاً کل فرایند را اجرا کند؛ تقسیم وظایف پیش‌فرض نیست. هیچ روش پردازش یا خانواده مدل در سطح پروژه از پیش ممنوع نیست. روش‌ها باید روی داده واقعی آزموده شوند و منشأ خروجی‌ها شفاف بماند. این دستورالعمل‌ها جایگزین سیاست‌های واقعی ارائه‌دهندگان یا قوانین قابل اعمال نیستند.

## Pipeline قابل اجرا
از ویدئوی خام تا خروجی جداشده و مستند، با یک فرمان:
```bash
pip install -r requirements.txt && pip install --no-deps facexlib==0.3.0
export CCTV_WEIGHTS=~/weights
python -m cctv_pipeline fetch-weights retinaface SCUNet_psnr SwinIR_psnr_x4
python -m cctv_pipeline run VIDEO.dav --config configs/default.yaml --out runs/NAME
```
[راهنمای اجرا](docs/PIPELINE_FA.md) · [مقایسه مدل‌ها](docs/MODELS_FA.md) · [مشخصات دوربین](docs/CAMERA_FA.md) · [GPU و هزینه](docs/GPU_FA.md) · [گزارش مهندسی](docs/ENGINEERING_REPORT_FA.md)

## ساختار پوشه‌ها
- `cctv_pipeline/`, `configs/`, `tests/`, `tools/`, `benchmarks/`, `docs/` — کد، تنظیمات، تست و مستندات Pipeline
- `05_RESTART_2026-12-28/` — ممیزی و آزمایش‌های شروع مجدد
- `01_REPORTS/` — گزارش‌های نهایی، جدول‌های CSV، مانیفست فایل‌ها و گزارش فنی PDF
- `02_CAM1_CAM7_AND_STORYBOARD/` — بازسازی‌های دوربین‌های `cam1` و `cam7` و استوری‌بورد مسیر تردد
- `03_CAM3_SUSPECT/` — بازسازی‌های دوربین `cam3` و مقایسه قبل/بعد
- `04_FULL_ZIP_ARCHIVE/` — محتوای بازشده بسته `CCTV_FORENSIC_FULL_PACKAGE.zip`
- `CLIPS/` — کلیپ‌های بدون افت و خام HEVC، بررسی دوربین‌ها، مقایسه‌ها و فایل‌های صوتی
  - `CLIPS/FACE/` — خروجی‌های بازسازی چهره و آزمون‌های ناحیه چشم
  - `CLIPS/FACE_V2/` — خروجی‌های پردازش و ترکیبی نسخه دوم
  - `CLIPS/FACE_V3/` — بازسازی طبیعی و گزارش نواحی قابل مشاهده/نامطمئن
  - `CLIPS/FACE_V4/` — پرتره‌های تخمینی هوش مصنوعی؛ جزئیات تخمینی باید از شواهد منبع جدا بمانند
  - `CLIPS/FACE_V5_80_20/` — آزمایش ترکیب فرکانسی و IBP؛ نسبت L2 را درصد اطلاعات واقعی تلقی نکنید
  - `CLIPS/ADVANCED_3METHODS/` — روش‌های مهندسی تصویر
  - `CLIPS/CROSS_MATRIX_3x4/` — ماتریس مقایسه روش‌ها؛ اجماع الگوریتمی اثبات اصالت نیست
  - `CLIPS/EYE_SPECIALIST/` و `CLIPS/EYE_PRO_RECON/` — تحلیل و تخمین ناحیه چشم
  - `CLIPS/FINAL_PACKAGE/` — بسته خروجی تصاویر، ویدئوها و صوت

## قواعد علمی و منشأ خروجی
- فایل خام و فریم استخراج‌شدهٔ اصلی را حفظ کنید.
- خروجی‌ها را به‌صورت `SOURCE-OBSERVED`, `PROCESSING-RECOVERED`, `MODEL-ESTIMATED` یا `UNVERIFIED` برچسب بزنید.
- خروجی مولد/تخمینی یک نتیجه آزمایشی معتبر است، اما نباید به‌عنوان پیکسل اصیل دوربین یا حقیقت قطعی معرفی شود.
- شکست یک مدل روی تصویر نامرتبط یا تشخیص کاذب را به عملکرد آن روی چهره واقعی تعمیم ندهید.
- ادعای «غیرممکن» را فقط به داده و روش مشخصی محدود کنید که واقعاً آزموده شده است.
- معیارهای sharpness، SSIM، PSNR، RMSE و L2 به‌تنهایی اصالت جزئیات را ثابت نمی‌کنند.

## لینک‌های مرتبط در گوگل درایو
- پوشه اصلی نتایج: https://drive.google.com/drive/folders/1q_4mZNiJHJq631wgWYkiCg3x9t5CIAxu
- پوشه فایل ZIP کامل: https://drive.google.com/file/d/1EpswOoHd5ytnT1fp3rH5OXFl3_MHNTkt/view
- پوشه فایل‌های خام دوربین: https://drive.google.com/drive/folders/1h2UCySBaoloog97YiHYhvHkjZUW3AFgS


## پروتکل اجرای مستقل و کامل مدل‌ها
- راهنمای اصلی اجرا: [پروتکل سرتاسری بازسازی و اعتبارسنجی (فارسی)](MODEL_GUIDANCE/END_TO_END_RECONSTRUCTION_PROTOCOL_FA.md)
- این پروتکل همه مسیرهای کلاسیک، چندفریمی، super-resolution، face restoration و generative/diffusion را به‌عنوان گزینه‌های آزمایشی می‌پذیرد.
- نسخه‌های غیرمولد فقط baseline هستند و محدودیت کلی برای مدل‌های مولد محسوب نمی‌شوند.
- هر عامل باید مستقل از ابتدا تا انتها آزمایش کند، چند نامزد بسازد، اعتبارسنجی کند و گزارش نهایی تحویل دهد.
- نسبت L2 یا ترکیب لایه‌ها «درصد اطلاعات واقعی» نیست؛ اصلاحیه‌های V5 را در ابتدای تفسیر نتایج رعایت کنید.
