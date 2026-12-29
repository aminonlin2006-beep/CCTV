# دفترچه Kaggle برای بازسازی تخمینی چهره
- `run.py` منبع اصلی، `build.py` سازنده `cctv_face_kaggle.ipynb`.
- مدل: SDXL base 1.0 + ControlNet tile، بدون توکن. ورودی `generator_input.png` در مخزن نیست و باید Private آپلود شود.
- آزمایش‌شده: کل مسیر روی CPU با مدل‌های کوچک بدون آموزش (diffusers 0.44.0، transformers 5.27.1، accelerate 1.16.0)، اندازه ساخت 128.
- آزمایش‌نشده: مدل واقعی، GPU و fp16.
- خروجی MODEL-ESTIMATED است و برای شناسایی افراد معتبر نیست.
