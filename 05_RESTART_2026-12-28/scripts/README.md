# بازتولید آزمایش‌ها
پیش‌نیاز: Python 3.13، `ffmpeg` با libx265، و `pip install -r ../results/requirements.lock.txt`.

پوشه `$CCTV_DEPS` باید شامل این‌ها باشد:
- `weights/` : فایل‌های `../results/weights.sha256` (همه از GitHub Releases مخزن‌های رسمی)
- `RFPP/` : clone از `wzhouxiff/RestoreFormerPlusPlus`
- `ResShift/` : clone از `zsyOAOA/ResShift`

در یک پوشه کاری خالی (خارج از مخزن)، با `S` = مسیر همین پوشه و `R` = ریشه مخزن:
```bash
mkdir -p raw gt cam3
CCTV_REPO=$R python $S/map.py      # راستی‌آزمایی نگاشت فریم: باید اختلاف 0.0 بدهد
ffmpeg -i $R/CLIPS/cam3_01-56-32_to_41_orig_hevc_audio.mp4 -vf "select='between(n,75,215)',crop=260:240:880:660" -vsync 0 -start_number 2320 raw/c55_f%05d.png
ffmpeg -i $R/CLIPS/cam3_01-50-19_to_24_orig_hevc_audio.mp4 -vf "select='between(n,105,130)',crop=520:320:1400:760" -vsync 0 -start_number 524 raw/c50_f%05d.png
python $S/exp1_gt.py 28; python $S/exp1_gt.py 36
for k in eye_brow_nose_crossGOP ear_cheek_sameGOP nose_moustache_sameGOP; do python $S/exp2_cam3.py $k; done
python $S/board.py; python $S/gs.py
python $S/exp3_resshift.py NAME INPUT_3x.png SIZE_1x OUT_PREFIX
```
`meta.py` فایل‌های `*.frames` را از `ffprobe -show_entries frame=pict_type,pkt_size -of csv=p=0` می‌خواند. زمان‌های UTC از شماره فریم ÷ ۲۵ محاسبه شده‌اند، نه از PTS دوربین.
اندازه پیش‌پردازش: روشنایی / صدک 99.5، سپس گاما 0.7، یکسان برای همه روش‌ها. زمان اجرا روی ۴ هسته: آزمایش ۲ حدود ۷ دقیقه (سه فرایند موازی).
