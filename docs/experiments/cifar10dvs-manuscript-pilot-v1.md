# پایلوت دقت CIFAR10-DVS برای نسخهٔ پنجم

هدف، گزارش دقت اولیهٔ سه مدل `SE-adLIF`، `MT` و `DTH` به استاد با یک بذر آموزشی مشترک (`42`) است. `MT` دو جریان تطبیقی با مقیاس‌های زمانی متفاوت دارد. `DTH` آستانهٔ شلیک پویا دارد. هر دو سازوکار با مرجع مشترک `SE-adLIF` و تابع هدف طبقه‌بندی یکسان ارزیابی می‌شوند. [درخواست استاد](../../manuscript/guidance/v04-supervisor-feedback.md) · [نقشهٔ راه مقاله](../../manuscript/drafts/v05/roadmap.md)

## پروتکل پایلوت

- از ۱۰٬۰۰۰ ضبط منتشرشده، برای هر کلاس ۷۲۰ نمونهٔ آموزش، ۱۸۰ نمونهٔ اعتبارسنجی و ۱۰۰ نمونهٔ آزمون با بذر ثابت تقسیم `42` انتخاب می‌شود. طبقه‌بندی روی فایل‌ها انجام می‌شود و شناسهٔ هر ضبط در `PILOT_DATA_MANIFEST.json` ثبت می‌شود. این نسبت از شیوهٔ تقسیم ۹۰/۱۰ و سپس اختصاص ۲۰٪ بخش آموزش به اعتبارسنجی پیروی می‌کند. [مقالهٔ مجموعه‌داده](https://doi.org/10.3389/fnins.2017.00309) · [نمونهٔ پروتکل اعتبارسنجی](https://doi.org/10.3389/fnins.2020.00439)
- داده‌ها در ۴۸ بازهٔ زمانی برابر از نخستین رخداد تا ۱٫۳ ثانیه بعد کدگذاری می‌شوند. هر سلول از شبکهٔ `32×32` حضور رخداد را برای یکی از دو قطبیت نشان می‌دهد. هر فریم پس از تخت‌کردن ۲۰۴۸ ورودی دارد. همهٔ نمونه‌ها، شامل فریم‌های خالی، با همین تبدیل ثابت پردازش می‌شوند. کدگذاری برای این پایلوت انتخاب شده است. [کد آماده‌سازی داده](../../scripts/prepare_cifar10dvs.py)
- هر سه مدل با دو لایهٔ ۳۶۰ نورونی، ۴۰ دوره، دستهٔ `128` و نرخ یادگیری `0.003` آموزش می‌بینند. تنظیمات مشترک از `paper_baseline.yaml` به ارث می‌رسند و مقادیر اختصاصی `CIFAR10-DVS` در پیکربندی جدا ثبت شده‌اند. میانگین خروجی غشا برای تصمیم هر ضبط به کار می‌رود. [پیکربندی مقایسه](../../config/comparison/CIFAR10DVS.yaml) · [پیکربندی DTH](../../config/experiment/CIFAR10DVS_DTH_SE_adLIF.yaml)
- انتخاب چک‌پوینت با بیشترین دقت اعتبارسنجی انجام می‌شود. پس از تکمیل بودجهٔ آموزش، دقت و زیان آزمون همان چک‌پوینت ثبت می‌شود. نتیجهٔ پایلوت دامنهٔ دقت بین سه مدل برای یک بذر را توصیف می‌کند.

## راه‌اندازی روی یک رایانه

فرمان‌ها را از ریشهٔ مخزن در PowerShell اجرا کنید. رمزگشای `AEDAT4` برای آماده‌سازی داده با نسخهٔ زیر نصب می‌شود.

```powershell
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: --no-deps aedat==2.2.0
```

آرشیو رسمی مورد استفادهٔ `Tonic` حدود ۱۱٫۲ گیگابایت است. فایل کامل را در `data/CIFAR10DVS/CIFAR10DVS.zip` بگذارید. اگر دانلود در جریان است، تا پایان همان انتقال صبر کنید. دستور زیر برای بارگیری یا ادامهٔ انتقال متوقف‌شده است. آماده‌ساز قبل از رمزگشایی، چک‌سام آرشیو را با مقدار ثبت‌شدهٔ `Tonic` تطبیق می‌دهد. [آرشیو Figshare](https://api.figshare.com/v2/file/download/38023437) · [مشخصات Tonic](https://tonic.readthedocs.io/en/develop/generated/tonic.datasets.CIFAR10DVS.html)

```powershell
New-Item -ItemType Directory -Force data/CIFAR10DVS | Out-Null
curl.exe --fail --location --continue-at - --output data/CIFAR10DVS/CIFAR10DVS.zip.part https://api.figshare.com/v2/file/download/38023437
if ($LASTEXITCODE -eq 0) {
    Move-Item -LiteralPath data/CIFAR10DVS/CIFAR10DVS.zip.part -Destination data/CIFAR10DVS/CIFAR10DVS.zip
}
```

آماده‌سازی یک بار انجام می‌شود. پیش‌بررسی بعدی هش داده و پیکربندی هر سه اجرا را کنترل می‌کند. فرمان سوم آموزش را به‌ترتیب روی همان رایانه راه می‌اندازد.

```powershell
.\.venv\Scripts\python.exe -m scripts.run_cifar10dvs_pilot --prepare-data
.\.venv\Scripts\python.exe -m scripts.run_cifar10dvs_pilot --check-only
.\.venv\Scripts\python.exe -m scripts.run_cifar10dvs_pilot
```

اگر اجرای آموزشی قطع شود، همان دستور سوم را تکرار کنید. `runner.py` اجراهای کامل را رد می‌کند و ادامهٔ اجرای نیمه‌تمام را با `last.ckpt` انجام می‌دهد. از همان ریشهٔ خروجی استفاده کنید تا هر سه مدل به تقسیم و کدگذاری ثبت‌شده متصل بمانند.

## شواهد نتیجه

خروجی هر سه مدل در `results/experiments/cifar10dvs_pilot_v1` قرار می‌گیرد. `SUMMARY.md` و `SUMMARY.json` پس از تطبیق تاریخچهٔ دقت اعتبارسنجی، رکورد آزمون و هش چک‌پوینت هر سه اجرا ایجاد می‌شوند. فایل `TEST_RESULTS.json` کنار هر اجرا ذخیره می‌شود. دامنهٔ گزارش به دقت و زیان اختصاص دارد. در صورت نیاز می‌توان گزارش را از شواهد سه اجرای کامل دوباره ساخت.

```powershell
.\.venv\Scripts\python.exe -m scripts.run_cifar10dvs_pilot --report-only
```
