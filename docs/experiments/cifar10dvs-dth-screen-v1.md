# غربال تک‌بذری تنظیمات DTH روی CIFAR10-DVS

هدف این مرحله جست‌وجوی تنظیمی با دقت اعتبارسنجی بالاتر از ۶۰٪ است. هر شش اجرا از مقداردهی اولیهٔ تازه با بذر `123` آغاز می‌شوند و ۴۰ دوره دارند. ورودی دودویی، ۴۸ فریم، تقسیم ثابت، جابه‌جایی دوپیکسلی فقط در آموزش و لایه‌های بازگشتی `DTH` با اجرای مرجع تطبیق داده شده‌اند. بهترین دقت اعتبارسنجی مرجع ۴۹٫۲۸٪ است. [رکورد مرجع](../../results/experiments/cifar10dvs_spatial_shift_models_v1/DTH_SE_adLIF/CIFAR10DVS/seed_123/SPATIAL_SHIFT_RESULT.json)

## صف‌های اجرا

| رایانه | اجرای اول | اجرای دوم |
|---|---|---|
| ۱ | یک کانولوشن با گام ۲ | کاهش کسینوسی نرخ یادگیری |
| ۲ | دو کانولوشن با گام ۲ | هموارسازی برچسب |
| ۳ | دو کانولوشن و تجمیع بیشینه | کاهش کسینوسی و هموارسازی برچسب |

رایانه‌ها هم‌زمان می‌توانند کار کنند و هر رایانه دو اجرا را به‌ترتیب انجام می‌دهد. رایانهٔ ۱ از `.venv` و رایانه‌های ۲ و ۳ از `.ven` استفاده می‌کنند. برای پیش‌بررسی، گزینهٔ `--check-only` را به فرمان همان رایانه اضافه کنید.

```powershell
.\.venv\Scripts\python.exe -m scripts.run_cifar10dvs_dth_screen --pc 1
.\.ven\Scripts\python.exe -m scripts.run_cifar10dvs_dth_screen --pc 2
.\.ven\Scripts\python.exe -m scripts.run_cifar10dvs_dth_screen --pc 3
```

سه ورودی کانولوشنی با کرنل ۳ در ۳ و فعال‌ساز `ReLU` روی هر فریم جداگانه اعمال می‌شوند. ساختار تک‌لایه هشت کانال ۱۶ در ۱۶ می‌دهد. دو ساختار دیگر ۳۲ کانال ۸ در ۸ می‌دهند. هر سه، ۲۰۴۸ ویژگی در هر گام به لایهٔ اول `DTH` تحویل می‌دهند. کاهش کسینوسی از همان نرخ یادگیری آغازین `0.003` تا `0.0003` است. هموارسازی برچسب `0.1` فقط در زیان آموزش اعمال می‌شود.

## انتقال بین رایانه‌ها

کد، فرمان‌ها و دو رکورد کوچک مرجع `DTH` برای بذر `123` از طریق Git منتقل می‌شوند. اگر کش قبلی روی رایانه‌های ۲ و ۳ موجود باشد، برای شروع کپی دستی لازم نیست. در صورت نبود کش، فقط دو فایل `PILOT_DATA_MANIFEST.json` و `pilot_frames_packed.npy` باید در `data/CIFAR10DVS/` قرار بگیرند. شروع آموزش از مقداردهی اولیهٔ تازه است. [مانیفست کش](../../results/provenance/cifar10dvs-full-v1-data.json)

نتایج هر تنظیم در مسیر زیر ذخیره می‌شوند. برای مقایسهٔ اولیه، سه فایل `SPATIAL_SHIFT_RESULT.json`، `FULL_RUN_CONFIG.json` و `LAUNCH_ENVIRONMENTS.json` از هر اجرا از طریق Git قابل انتقال‌اند. چک‌پوینت‌ها و لاگ‌های خام برای بازبینی کامل از مسیر مشابه به‌صورت دستی منتقل می‌شوند.

```text
results/experiments/cifar10dvs_dth_screen_v1/<configuration>/DTH_SE_adLIF/CIFAR10DVS/seed_123/
```

پس از جمع‌شدن شش نتیجه، فرمان زیر روی رایانهٔ ۱ جدول دقت اعتبارسنجی، اختلاف با مرجع، زیان و دورهٔ منتخب را ایجاد می‌کند. فایل `SUMMARY.md` در ریشهٔ مطالعه ذخیره می‌شود. در ارزیابی، یک بذر برای غربال تنظیمات استفاده می‌شود و تنظیم امیدوارکننده پیش از نتیجه‌گیری روی بذر دیگری بررسی خواهد شد.

```powershell
.\.venv\Scripts\python.exe -m scripts.run_cifar10dvs_dth_screen --report-only
```

## تکرار تنظیم تجمیع بیشینه روی بذر ۴۲

تکرار از مقداردهی اولیهٔ تازه آغاز می‌شود. معماری کانولوشنی با تجمیع بیشینه، ورودی دودویی، جابه‌جایی دوپیکسلی، تقسیم داده و بودجهٔ ۴۰ دوره از اجرای منتخب بذر `123` به ارث می‌رسند. معیار مقایسه بهترین دقت اعتبارسنجی در برابر مرجع هم‌بذر ۴۸٫۲۸٪ است. اجرای منتخب بذر `123` به ۵۷٫۳۹٪ رسیده بود. ارزیابی به اعتبارسنجی محدود است. [نتیجهٔ بذر ۱۲۳](../../results/experiments/cifar10dvs_dth_screen_v1/pooled/DTH_SE_adLIF/CIFAR10DVS/seed_123/SPATIAL_SHIFT_RESULT.json) · [مرجع بذر ۴۲](../../results/experiments/cifar10dvs_spatial_shift_models_v1/DTH_SE_adLIF/CIFAR10DVS/seed_42/SPATIAL_SHIFT_RESULT.json)

فرمان تکرار از ریشهٔ مخزن روی رایانهٔ ۱ اجرا می‌شود. گزینهٔ `--check-only` تطابق پیکربندی و داده را بررسی می‌کند. خروجی در `results/experiments/cifar10dvs_dth_pooled_confirmation_v1/DTH_SE_adLIF/CIFAR10DVS/seed_42/` قرار می‌گیرد.

```powershell
.\.venv\Scripts\python.exe -m scripts.run_cifar10dvs_dth_pooled_confirmation
```

آزمون جداگانهٔ هر دو چک‌پوینت منتخب اعتبارسنجی روی همان ۱۰۰۰ ضبط قبلی با استنتاج معمول انجام می‌شود. نتایج آزمون اکتشافی‌اند. فرمان آزمون روی رایانهٔ ۱ اجرا می‌شود و جدول دقت آموزش، اعتبارسنجی و آزمون را در `results/experiments/cifar10dvs_dth_pooled_test_v1/SUMMARY.md` ذخیره می‌کند.

```powershell
.\.venv\Scripts\python.exe -m scripts.test_cifar10dvs_dth_pooled
```

## پایلوت حذف تصادفی کانال در ورودی کانولوشنی

پایلوت محلی برای `DTH` با تجمیع بیشینه و بذر `123` از مقداردهی اولیهٔ تازه آغاز می‌شود. در آموزش، پس از کانولوشن اول و فعال‌ساز `ReLU`، هر کانال با احتمال `0.1` حذف می‌شود. ماسک هر ضبط در همهٔ فریم‌ها و موقعیت‌های مکانی مشترک است. بهترین دقت اعتبارسنجی در بودجهٔ ۴۰ دوره با مقدار ۵۷٫۳۹٪ از اجرای مرجع هم‌بذر مقایسه می‌شود. [نتیجهٔ مرجع](../../results/experiments/cifar10dvs_dth_screen_v1/pooled/DTH_SE_adLIF/CIFAR10DVS/seed_123/SPATIAL_SHIFT_RESULT.json)

فرمان پایلوت از ریشهٔ مخزن روی رایانهٔ ۱ اجرا می‌شود. گزینهٔ `--check-only` پیکربندی و کش را بررسی می‌کند. خروجی در `results/experiments/cifar10dvs_dth_channel_dropout_v1/DTH_SE_adLIF/CIFAR10DVS/seed_123/` قرار می‌گیرد.

```powershell
.\.venv\Scripts\python.exe -m scripts.run_cifar10dvs_dth_channel_dropout
```

تکرار بذر `42` همان تنظیم حذف تصادفی کانال را از مقداردهی اولیهٔ تازه در ۴۰ دوره اجرا کرد. بهترین دقت اعتبارسنجی ۵۵٫۵۶٪ بود، ۱٫۷۸ واحد درصد کمتر از مرجع هم‌بذر. [نتیجهٔ تکرار روی بذر ۴۲](../../results/experiments/cifar10dvs_dth_channel_dropout_confirmation_v1/DTH_SE_adLIF/CIFAR10DVS/seed_42/SPATIAL_SHIFT_RESULT.json) · [شاهد مرجع بذر ۴۲](../../results/experiments/cifar10dvs_dth_pooled_confirmation_v1/DTH_SE_adLIF/CIFAR10DVS/seed_42/SPATIAL_SHIFT_RESULT.json)

```powershell
.\.venv\Scripts\python.exe -m scripts.run_cifar10dvs_dth_channel_dropout_confirmation
```
