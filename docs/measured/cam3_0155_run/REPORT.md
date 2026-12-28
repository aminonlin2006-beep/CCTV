# گزارش اجرا: cam3_0155_01.mkv

وضعیت: `ok` | نسخه: 1.0.0 | زمان: 57.2 ثانیه

| مشخصه | مقدار اندازه‌گیری‌شده |
|---|---|
| کدک / اندازه | hevc، 1920×1080 |
| فریم / مدت | 1350 فریم، 54.00 ثانیه |
| نرخ فریم | 25.0 (constant) |
| بیت‌ریت واقعی ویدئو | 1048.8 kbps |
| فاصله keyframe | 50 تا 50 |
| QP میانه | 29.00 |
| محدوده روشنایی | full (set in config) |

## خروجی‌ها

- `A_original_evidence/`: کپی بدون افت فریم‌ها، شناسه، زمان و هش.
- `B_non_generative_enhancement/`: بهبود غیرمولد. خروجی مدل‌ها همچنان `MODEL-ESTIMATED` است.
- `C_generative_restoration/`: خروجی مولد با برچسب AI-GENERATED. مدرک نیست.

| فایل | برچسب | شباهت به ورودی (SSIM) | جابه‌جایی خطوط، صدک ۹۵ (px) | نسبت جزئیات |
|---|---|---|---|---|
| `B_non_generative_enhancement/subject1/f769a603_f000942_plain.png` | PROCESSING-RECOVERED | - | - | - |
| `B_non_generative_enhancement/subject1/f769a603_f000942_light.png` | PROCESSING-RECOVERED | - | - | - |
| `B_non_generative_enhancement/subject1/f769a603_f000945_plain.png` | PROCESSING-RECOVERED | - | - | - |
| `B_non_generative_enhancement/subject1/f769a603_f000945_light.png` | PROCESSING-RECOVERED | - | - | - |
| `B_non_generative_enhancement/subject1/f769a603_f000947_plain.png` | PROCESSING-RECOVERED | - | - | - |
| `B_non_generative_enhancement/subject1/f769a603_f000947_light.png` | PROCESSING-RECOVERED | - | - | - |
| `B_non_generative_enhancement/subject1/f769a603_f000958_plain.png` | PROCESSING-RECOVERED | - | - | - |
| `B_non_generative_enhancement/subject1/f769a603_f000958_light.png` | PROCESSING-RECOVERED | - | - | - |
| `B_non_generative_enhancement/subject1/f769a603_f000966_plain.png` | PROCESSING-RECOVERED | - | - | - |
| `B_non_generative_enhancement/subject1/f769a603_f000966_light.png` | PROCESSING-RECOVERED | - | - | - |
| `B_non_generative_enhancement/subject1/f769a603_f000942_SCUNet_psnr.png` | MODEL-ESTIMATED | 0.936 | 0.29 | 0.75 |
| `B_non_generative_enhancement/subject1/f769a603_f000945_SCUNet_psnr.png` | MODEL-ESTIMATED | 0.941 | 0.26 | 0.76 |
| `B_non_generative_enhancement/subject1/f769a603_f000947_SCUNet_psnr.png` | MODEL-ESTIMATED | 0.937 | 0.23 | 0.75 |
| `B_non_generative_enhancement/subject1/f769a603_f000958_SCUNet_psnr.png` | MODEL-ESTIMATED | 0.946 | 0.34 | 0.74 |
| `B_non_generative_enhancement/subject1/f769a603_f000966_SCUNet_psnr.png` | MODEL-ESTIMATED | 0.947 | 0.38 | 0.72 |
| `B_non_generative_enhancement/subject1/f769a603_f000942_SwinIR_psnr_x4.png` | MODEL-ESTIMATED | 0.984 | 0.25 | 1.24 |
| `B_non_generative_enhancement/subject1/f769a603_f000945_SwinIR_psnr_x4.png` | MODEL-ESTIMATED | 0.986 | 0.27 | 1.23 |
| `B_non_generative_enhancement/subject1/f769a603_f000947_SwinIR_psnr_x4.png` | MODEL-ESTIMATED | 0.984 | 0.19 | 1.22 |
| `B_non_generative_enhancement/subject1/f769a603_f000958_SwinIR_psnr_x4.png` | MODEL-ESTIMATED | 0.989 | 0.21 | 1.19 |
| `B_non_generative_enhancement/subject1/f769a603_f000966_SwinIR_psnr_x4.png` | MODEL-ESTIMATED | 0.989 | 0.30 | 1.21 |

این اعداد فقط فاصله از تصویر ورودی را نشان می‌دهند، نه درستی جزئیات یا هویت را.
