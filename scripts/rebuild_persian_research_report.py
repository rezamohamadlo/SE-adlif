"""Presentation-only report revision from authenticated, already saved summaries.

No inference, fitting, resampling, new seed aggregation or scientific execution.
All plotted means/SDs and numerical table entries come directly from saved files.
"""
import hashlib
import json
from pathlib import Path
import re
import shutil

from project_paths import ROOT, local_path, portable_path

ARCHIVE = ROOT / 'reports/archive/2026-11-21-temporal-permutation-report-revision'
EXPORT = ROOT / 'docs/exports/persian-research-report-1405-08-30'
RESULTS = ROOT / 'results/experiments/adaptation_temporal_permutation_finalized_v1'
PAIRS = {'amt_mt': 'AMT / MT', 'mt_tc': 'MT-TC / MT', 'sa_mt': 'SA-MT / MT', 'lt_dth': 'LT-DTH / DTH'}
ORDER = ['amt_mt', 'mt_tc', 'sa_mt', 'lt_dth']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def table(headers, rows):
    return '\n\n<div dir="ltr">\n\n' + '\n'.join([
        '| ' + ' | '.join(headers) + ' |', '|' + '|'.join('---' for _ in headers) + '|',
        *['| ' + ' | '.join(map(str, r)) + ' |' for r in rows]]) + '\n\n</div>\n\n'


def metric(row, key, percentage=False):
    v = row['metrics'][key]
    factor = 100 if percentage else 1
    return f"{v['mean'] * factor:.4f} ± {v['sample_sd'] * factor:.4f}"


def figures(rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figures_root = EXPORT / 'figures'
    figures_root.mkdir(parents=True, exist_ok=True)
    indexed = {(r['dataset'], r['pair'], r['width']): r for r in rows}
    for kind in ('accuracy', 'delta'):
        fig, axes = plt.subplots(2, 4, figsize=(15, 7), constrained_layout=True)
        for i, ds in enumerate(('SHD', 'SSC')):
            for j, pair in enumerate(ORDER):
                ax = axes[i, j]
                data = [indexed[ds, pair, w] for w in (5, 10, 20)]
                if kind == 'accuracy':
                    for side, color, marker in [('parent', '#2b6c91', 'o'), ('variant', '#bc632b', 's')]:
                        clean = data[0]['metrics'][f'clean_{side}_accuracy']
                        vals = [clean['mean']] + [r['metrics'][f'permuted_{side}_accuracy']['mean'] for r in data]
                        sds = [clean['sample_sd']] + [r['metrics'][f'permuted_{side}_accuracy']['sample_sd'] for r in data]
                        ax.errorbar(range(4), [v * 100 for v in vals], yerr=[v * 100 for v in sds],
                                    color=color, marker=marker, capsize=3, label=side)
                    ax.set_xticks(range(4), ['Clean', '20', '40', '80'])
                    ax.set_ylim(0, 105)
                    ax.set_ylabel('Validation accuracy (%)')
                    ax.legend(fontsize=8)
                else:
                    ax.errorbar(range(3), [r['mean_delta_benefit'] for r in data],
                                yerr=[r['sample_sd'] for r in data], marker='o', capsize=4, color='#2b6c91')
                    ax.axhline(0, color='#56636a', linewidth=.8)
                    for rep, seed in enumerate(('42', '123', '456')):
                        ax.scatter([x + (rep - 1) * .06 for x in range(3)],
                                   [r['per_seed'][seed] for r in data], s=18, alpha=.75,
                                   marker=['x', '+', '1'][rep], label='seed ' + seed)
                    ax.set_xticks(range(3), ['20', '40', '80'])
                    ax.set_ylabel('Delta loss benefit (CE)')
                    ax.legend(fontsize=7)
                ax.set_title(('SHD*' if ds == 'SHD' else ds) + ' — ' + PAIRS[pair])
                ax.set_xlabel('Permuted window width (ms)')
                ax.grid(axis='y', alpha=.2)
        fig.suptitle('Saved full-validation temporal-permutation results; three training seeds; error bars = sample SD', fontsize=12)
        fig.savefig(figures_root / ('temporal_permutation_' + kind + '.png'), dpi=180)
        plt.close(fig)


def main():
    EXPORT.mkdir(parents=True, exist_ok=True)
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    archived = []
    for name in ['supervisor-guideline-report-fa.md', 'supervisor-guideline-report-fa.pdf',
                 'research-report-fa.md', 'research-report-fa.docx']:
        source, destination = ROOT / name, ARCHIVE / name
        if source.exists() and not destination.exists():
            shutil.copy2(source, destination)
        if destination.exists():
            archived.append(dict(historical_path=name, archive_path=portable_path(destination), sha256=sha(destination)))
    base = (ARCHIVE / 'research-report-fa.md').read_text(encoding='utf-8')
    complete = json.loads((RESULTS / 'COMPLETE.json').read_text())
    review = json.loads((RESULTS / 'POST_RUN_REVIEW.json').read_text())
    assert review['status'] == 'verification_passed' and review['return_code'] == 0
    assert sha(RESULTS / 'COMPLETE.json') == review['complete_sha256']
    assert complete['outputs'][portable_path(RESULTS / 'SUMMARY.json')] == sha(RESULTS / 'SUMMARY.json')
    rows = json.loads((RESULTS / 'SUMMARY.json').read_text())['results']
    assert len(rows) == 24
    rows = sorted(rows, key=lambda r: (['SHD', 'SSC'].index(r['dataset']), ORDER.index(r['pair']), r['width']))
    figures(rows)
    base = base.replace('# گزارش پژوهش\n\n## ارتباط آمار زمانی ورودی با عملکرد سازوکارهای تطبیقی در شبکه‌های عصبی اسپایکی',
        '# ارتباط آمار زمانی ورودی با عملکرد سازوکارهای تطبیقی در شبکه‌های عصبی اسپایکی')
    base = base.replace('**تاریخ تهیه: ۱۷ نوامبر ۲۰۲۶**', '**تاریخ گزارش: ۳۰ آبان ۱۴۰۵**')
    base = base.replace('**وضعیت: گزارش فارسیِ نتایج اجراشده و تأییدشده در دامنهٔ اکتشافی ثبت‌شده**',
        '**نسخهٔ به‌روزشده با نتایج کامل تغییر ترتیب زمانی در SHD* و SSC؛ شواهد اعتبارسنجی اکتشافی**')
    intro = 'متن و جدول‌ها بر اساس شواهد ذخیره‌شده تدوین شده‌اند؛ در تدوین گزارش، آموزش، ارزیابی عصبی، استخراج ویژگی، برازش یا نمونه‌گیری مجددی انجام نشده است.'
    base = base.replace(intro, intro + '\n\nدر این نسخه، [نتایج کامل و تأییدشدهٔ تغییر ترتیب پنجره‌ها](results/experiments/adaptation_temporal_permutation_finalized_v1/SUMMARY.json) نیز وارد شده‌اند. این آزمایش روی همهٔ ۱۶۳۱ رکورد SHD* و ۹۹۸۱ رکورد SSC، با سه بذر آموزش انجام شد؛ پایلوت ۴۰ رکوردی مبنای نتیجه‌گیری نهایی این بخش نیست. آزمایش تغییر ترتیب در ECG انجام نشده و محدودیت آن صریح گزارش می‌شود.\n\nگزارش در چهار بخش تنظیم شده است: **۱) عملکرد و هزینه؛ ۲) نمودارها و ویژگی‌های زمانی؛ ۳) رابطهٔ آماری ویژگی و مزیت مدل؛ ۴) آزمایش‌های کنترل‌شده و ارزیابی فرضیه‌ها.**')
    base = base.replace('این مشاهدات، با ادعای مقاومت عمومی یا توجه علّی یک مدل برابر نیستند.',
        'در آزمایش کامل تغییر ترتیب، دقت مطلق هر دو عضو مقایسه به‌شدت افت می‌کند؛ جهت مزیت نسبی نیز به پهنای پنجره و بذر وابسته است. این مشاهدات، با ادعای مقاومت عمومی یا توجه علّی یک مدل برابر نیستند.')
    base = base.replace('## بخش اول ـ عملکرد چهار سازوکار و هزینهٔ محاسباتی',
        '## بخش اول ـ مقایسهٔ عملکرد چهار الگوریتم و خط پایه‌های متناظر روی سه مجموعه‌داده')
    base = base.replace('## بخش دوم ـ ویژگی‌های زمانی ورودی و الگوهای تشخیصی',
        '## بخش دوم ـ نمودارهای ویژگی‌های زمانی و الگوهای ورودی')
    base = base.replace('## بخش سوم ـ رابطهٔ آماری ویژگی ورودی با مزیت مدل',
        '## بخش سوم ـ تحلیل آماری رابطهٔ ویژگی‌های داده با مزیت نسبی الگوریتم‌ها')
    base = base.replace('## بخش چهارم ـ آزمایش‌های کنترل‌شده و ارزیابی فرضیه‌ها',
        '## بخش چهارم ـ نتایج آزمایش‌های کنترل‌شده و ارزیابی فرضیه‌های پژوهش')
    base = base.replace('| جابه‌جایی محدود رخداد برای ورودی تشخیصی |',
        '| جایگشت پنجره‌های ۵/۱۰/۲۰ فریم در SHD*/SSC | طول، dtype، شمارش هر کانال، محتوای داخل پنجره، برچسب و ماسک؛ burn-in و پنجرهٔ انتهایی ناقص | ترتیب و مرز پنجره‌ها و وابستگی‌های زمانی بلندمدت تغییر می‌کنند؛ حفظ برچسب عددی به معنی حفظ معنای گفتاری نیست. |\n| جابه‌جایی محدود رخداد برای ورودی تشخیصی |')
    base = base.replace('آزمایش جابه‌جایی ترتیب پنجره‌ها در دامنهٔ اجراشده قرار ندارد. جابه‌جایی محدود رخداد در تحلیل تشخیصی، جایگزین همان آزمایش نیست.',
        'سه مداخلهٔ اصلی در این بخش به‌ترتیب تغییر مقیاس زمانی، تغییر ترتیب پنجره‌ها و کاهش تراکم ارائه می‌شوند. جایگشت کامل پنجره‌ها در SHD*/SSC اجرا شده است؛ آزمایش جابه‌جایی محدود رخداد برای ورودی تشخیصی، مطالعه‌ای جدا با بودجه و هدف متفاوت است.')
    start = base.index('### ۴ـ۲. اثر حذف و تغییر مقیاس زمانی')
    stop = base.index('### ۴ـ۳. ورودی تشخیصی', start)
    old_interventions = base[start:stop]
    table_lines = [line for line in old_interventions.splitlines() if line.startswith('|')]
    head = table_lines[:2]
    time_rows = [line for line in table_lines[2:] if 'مقیاس زمانی' in line]
    deletion_rows = [line for line in table_lines[2:] if 'حذف 0.1' in line]
    assert len(time_rows) == 24 and len(deletion_rows) == 12
    common = '''مقدار گزارش‌شده، **تغییر مزیت زیان نسبت به ورودی پاک** است. مقدار مثبت یعنی وضعیت نسبی نسخهٔ پیشنهادی در برابر والد بهتر شده است؛ ممکن است عملکرد مطلق هر دو مدل بدتر شده باشد. بازه‌های ذخیره‌شدهٔ SHD* و SSC از خانواده‌های اکتشافی پیشین می‌آیند؛ نباید آن‌ها را با انحراف معیار بذرها یا یک تضمین مشترک میان همهٔ مداخلات یکسان دانست. تحلیل ECG توصیفی است.

'''
    time_part = '### ۴ـ۲. آزمایش اول ـ تغییر مقیاس زمانی\n\n' + common + '<div dir="ltr">\n\n' + '\n'.join(head + time_rows) + '\n\n</div>\n\n'
    time_part += 'در SHD*، فشرده‌سازی 0.9 برای MT-TC تغییر مزیت −0.023025 واحد CE و بازهٔ مشروط منفی دارد. در SSC، کشش 1.1 برای LT-DTH تغییر مزیت +0.014089 و بازهٔ مشروط مثبت دارد. این دو نتیجه به همین داده‌ها و قراردادها محدودند؛ چون طول، نرخ و ساختار زمانی مشترکاً تغییر می‌کنند، اثر یک ویژگی یا سازوکار علّی به‌تنهایی جدا نمی‌شود. در دیگر حالت‌های SHD*/SSC این خانواده، بازه‌ها شامل صفرند.\n\n'
    permutation = '''### ۴ـ۳. آزمایش دوم ـ تغییر ترتیب پنجره‌های زمانی؛ نتایج کامل

**دامنهٔ این بخش، اعتبارسنجی کامل است، نه پایلوت.** چهار جفت مدل در سه بذر 42، 123 و 456 روی ۱۶۳۱ رکورد SHD* و ۹۹۸۱ رکورد SSC ارزیابی شده‌اند. هر ۳۶ کنترل پاکِ مدل/بذر پیش از مداخله گذشت. ۸۲۸۰ batch ذخیره شد و بستهٔ نهایی شامل ۱۲۵۴۰۹۶ ردیف زوجی در ۱۶۵۶ shard است؛ این تعداد ردیف، تعداد بذر مستقل یا حجم نمونهٔ مستقل آماری نیست. [بازبینی نهایی](results/experiments/adaptation_temporal_permutation_finalized_v1/POST_RUN_REVIEW.md) هویت خروجی و منابع را تأیید می‌کند.

ورودی فیزیکی پس از ده فریم burn-in به پنجره‌های غیرهمپوشان ۵، ۱۰ و ۲۰ فریم تقسیم شد؛ با فریم 4 ms، پهناها ۲۰، ۴۰ و ۸۰ میلی‌ثانیه‌اند. یک جایگشت مشترک برای همهٔ کانال‌ها اعمال شد. ترتیب درون پنجره، شمارش هر کانال، شمارش کل، طول، برچسب و ماسک ثابت ماندند؛ burn-in، padding مصنوعی و پنجرهٔ انتهایی ناقص جابه‌جا نشدند. با حداقل دو پنجره، ترتیب غیرهمانی انتخاب شد؛ جابه‌جایی بی‌اثر یا ناممکن حذف نشده است. این بخش از آمار ذخیره‌شده استفاده می‌کند و نسبت تازه‌ای از موارد بی‌اثر محاسبه نشده است.

برای هر پهنا سه تکرار تعیین‌پذیر وجود دارد. بذر جایگشت به مجموعه‌داده، شناسهٔ رکورد، پهنا و شمارهٔ تکرار وابسته است، نه بذر آموزش یا نام مدل. ورودی تغییرکرده در هر مقایسه برای والد و نسخه یکسان است. همان batchهای اصلی، حداقل padding و تجمیع نظارت‌شده با precision عادی `high` حفظ شده‌اند؛ جریمهٔ کمکی MT-TC وارد CE نشده است. کد علمی منجمدِ احرازشده از بازبینی `f0bf2e16` استفاده شده و با نسخه‌های جدیدتر کد ادغام‌شده جایگزین نشده است.

ابتدا سه تکرار درون هر رکورد/بذر میانگین‌گیری، سپس رکوردها درون همان بذر تجمیع شده‌اند. میانگین و SD نمونه‌ای جدول‌ها روی **سه بذر آموزش** است. SD بازهٔ اطمینان یا آزمون معنی‌داری نیست. برای این آزمایش p-value، bootstrap یا بازهٔ جمعیتی تازه‌ای تولید نشده است.

#### الف) عملکرد مطلق پس از جایگشت

جدول زیر دقت پس از جایگشت را نشان می‌دهد؛ خط پایهٔ پاک را باید از بخش اول خواند. افت شدید دقت هر دو مدل، حتی در حالتی که مزیت نسبی بهتر شده، بخش اصلی نتیجه است.
'''
    accuracy_rows = [[('SHD*' if r['dataset'] == 'SHD' else 'SSC'), PAIRS[r['pair']], f"{r['width']} / {r['width'] * 4}",
                      metric(r, 'permuted_parent_accuracy', True), metric(r, 'permuted_variant_accuracy', True)] for r in rows]
    permutation += table(['داده', 'نسخه / والد', 'پهنا؛ فریم / ms', 'دقت والد، درصد؛ میانگین ± SD', 'دقت نسخه، درصد؛ میانگین ± SD'], accuracy_rows)
    permutation += '![دقت پاک و پس از تغییر ترتیب در هر چهار مقایسه؛ خطاها SD سه بذرند](docs/exports/persian-research-report-1405-08-30/figures/temporal_permutation_accuracy.png)\n\n'
    permutation += '''#### ب) تغییر مزیت نسبی زیان و نتایج تک‌بذر

`delta_benefit = [CE(parent) - CE(variant)]_permuted - [CE(parent) - CE(variant)]_clean`

این اختلاف بر حسب واحد CE است، نه درصد یا واحد درصدی دقت. در ستون‌های بذر، مقادیر از پیش‌تجمیع‌شدهٔ هر بذر آمده‌اند؛ تکرارهای جایگشت، بذر آموزش تازه محسوب نشده‌اند.
'''
    delta_rows = [[('SHD*' if r['dataset'] == 'SHD' else 'SSC'), PAIRS[r['pair']], r['width'],
                   f"{r['mean_delta_benefit']:+.6f} ± {r['sample_sd']:.6f}",
                   *[f"{r['per_seed'][seed]:+.6f}" for seed in ('42', '123', '456')]] for r in rows]
    permutation += table(['داده', 'نسخه / والد', 'پهنا؛ فریم', 'تغییر مزیت CE؛ میانگین ± SD', 'بذر 42', 'بذر 123', 'بذر 456'], delta_rows)
    permutation += '''![تغییر مزیت CE بر اساس پهنای پنجره؛ نقطه‌های تک‌بذر و میانگین ± SD](docs/exports/persian-research-report-1405-08-30/figures/temporal_permutation_delta.png)

#### ج) خوانش مکانیزمی و حدود نتیجه

- **AMT:** در SHD* و پهنای ۵ فریم، تغییر مزیت در هر سه بذر مثبت است؛ میانگین +2.081038 واحد CE است. در ۱۰ و ۲۰ فریم علامت بذرها یکسان نیست و میانگین ۲۰ فریم منفی است. در SSC، همهٔ پهناها جهت‌های متفاوت میان بذرها دارند. بنابراین، نتیجه به پهنا و داده وابسته است و مقاومت عمومی AMT تأیید نمی‌شود.
- **LT-DTH:** در SHD* و پهناهای ۱۰ و ۲۰ فریم، هر سه تغییر مزیت مثبت‌اند؛ میانگین‌ها +1.954882 و +0.709102 واحد CE هستند. در ۵ فریم یک بذر منفی است. در SSC، با وجود میانگین‌های مثبت CE، بذر 456 در هر سه پهنا منفی است و میانگین دقت نسخه از والد کمتر است. این تفاوتِ معیارها و بذرها، ادعای تطبیق عمومی ثابت زمانی را محدود می‌کند.
- **MT-TC:** در SHD* میانگین تغییر مزیت CE در هر سه پهنا منفی است، ولی علامت بذرها یکسان نیست؛ هم‌زمان میانگین دقت نسخه پس از جایگشت در هر سه پهنا از والد بالاتر است. بنابراین CE و دقت پیام یکسانی ندارند. در SSC نیز جهت‌ها مختلط‌اند؛ برتری عمومیِ سازگاری زمانی از این نتایج به دست نمی‌آید.
- **SA-MT:** در SHD* میانگین تغییر مزیت از منفی در ۵ فریم به نزدیک صفر در ۱۰ و مثبت در ۲۰ فریم می‌رود، اما جهت‌های بذرها متفاوت‌اند. در SSC هر سه میانگین منفی است، ولی بذر 42 مثبت و دو بذر دیگر منفی‌اند. این نتیجه، اثر یکدستِ تنظیم مستقل تطبیق را تأیید نمی‌کند.

در SHD*، دقت پاک حدود ۹۹ درصد است، اما دقت مدل‌ها پس از جایگشت تقریباً در بازهٔ ۸ تا ۲۲ درصد قرار می‌گیرد. در SSC نیز دقت پاک حدود ۸۲ درصد به حدود ۸ تا ۱۹ درصد می‌رسد. این مقایسه نشان‌دهندهٔ وابستگی تصمیم به ترتیب زمانی در همین مداخله است؛ **مزیت نسبی مثبت در یک ورودی شدیداً تخریب‌شده، به معنی عملکرد خوب یا تعمیم بهتر روی ورودی طبیعی نیست.** حفظ برچسب عددی پس از جابه‌جایی پنجره‌ها، حفظ معنای کلمه یا کلاس را تضمین نمی‌کند. مرز پنجره‌ها و چند ویژگی زمانی نیز مشترکاً تغییر می‌کنند؛ ازاین‌رو این آزمایش به‌تنهایی علت تفاوت سازوکارهای تطبیقی را جدا نمی‌کند.

**ECG در این آزمایش اجرا نشده است.** ورودی علامت‌دار، برچسب‌های گام‌به‌گام، مرزهای نواحی بالینی و سیاست تبدیل بردار برچسب صفر به کلاس 0 باید هم‌زمان حفظ شوند. بلوک‌های امتیازدهی موجود، قرارداد مستقلِ علمی برای قابل‌جابه‌جابودن نواحی زمانی فراهم نمی‌کنند؛ بنابراین ECG تا تعیین قرارداد معتبر مسدود مانده است. تغییر ترتیب در SHD*/SSC را نباید به ECG تعمیم داد. نتایج حذف و بازنمونه‌گیری هم‌تراز ECG در بخش‌های دیگر، شواهد مستقلِ موجودند.

'''
    deletion = '### ۴ـ۴. آزمایش سوم ـ تغییر تراکم اسپایک\n\n' + common + '<div dir="ltr">\n\n' + '\n'.join(head + deletion_rows) + '\n\n</div>\n\n'
    deletion += 'در SHD*، حذف تصادفی ۱۰ درصد رخدادها برای LT-DTH تغییر مزیت −0.005778 واحد CE و بازهٔ مشروط منفی دارد؛ این شاهد به کاهش مزیت نسبی در همین قرارداد اشاره می‌کند. در سایر حالت‌های SHD*/SSC، بازه‌ها شامل صفرند. حذف رخداد هم نرخ و هم چند ویژگی زمانی را تغییر می‌دهد؛ این مداخله، آزمون تک‌عاملیِ تراکم مستقل از ساختار زمانی نیست. نتایج ECG فقط توصیفی‌اند.\n\n'
    base = base[:start] + time_part + permutation + deletion + base[stop:]
    base = base.replace('### ۴ـ۳. ورودی تشخیصی', '### ۴ـ۵. آزمایش تکمیلی ـ ورودی تشخیصی')
    base = base.replace('### ۴ـ۴. ارزیابی نهایی فرضیه‌های پژوهش', '### ۴ـ۶. ارزیابی نهایی فرضیه‌های پژوهش')
    base = base.replace('معیارهای پنجره‌ای میان بذرها جهت عوض می‌کنند و فشرده‌سازی SHD* اثر نسبی منفی دارد.',
        'معیارهای پنجره‌ای و نتایج جایگشت میان بذرها جهت عوض می‌کنند؛ در SHD* تغییر مزیت CE پس از جایگشت در میانگین هر سه پهنا منفی است، در حالی که دقت نسبی پیام متفاوتی دارد.')
    base = base.replace('روابط ACF شامل صفرند؛ اثر مثبت کشش SSC در کنار اثر منفی حذف SHD* قرار دارد و تغییرات ورودی تک‌عاملی نیستند.',
        'روابط ACF شامل صفرند؛ تغییر مزیت جایگشت SHD* در ۱۰/۲۰ فریم در سه بذر مثبت است، اما SSC جهت یکسان ندارد و دقت/CE همیشه همسو نیستند؛ تغییرات ورودی تک‌عاملی نیستند.')
    base = base.replace('رابطهٔ ویژگی‌ها در همهٔ داده‌ها/بذرها یکدست نیست؛ حساسیت جانشین نیز تنظیم علّی مسیرها را ثابت نمی‌کند.',
        'رابطهٔ ویژگی‌ها و اثر جایگشت میان داده‌ها/بذرها یکدست نیست؛ حساسیت جانشین نیز تنظیم علّی مسیرها را ثابت نمی‌کند.')
    base = base.replace('بازه‌های اصلی تضاد سریع/کند در SHD*/SSC شامل صفرند؛ اثر ACF در SHD* میان بذرها یک‌جهت نیست.',
        'بازه‌های تضاد سریع/کند شامل صفرند؛ اثر ACF میان بذرها یک‌جهت نیست و مزیت جایگشت SHD* در ۵ فریم به پهناها/داده‌های دیگر تعمیم نمی‌یابد.')
    base = base.replace('CV-ISI، جابه‌جایی ترتیب پنجره‌ها، آموزش روی دادهٔ تغییر‌یافته،',
        'CV-ISI، جایگشت دارای قرارداد برچسب معتبر در ECG، آموزش روی دادهٔ تغییر‌یافته،')
    base = base.replace('یا آزمون مستقیم ترتیب پنجره‌ها با بودجه و ماسک روشن.',
        'یا طراحی کنترل محلیِ ترتیب که تخریب معنای کلاس را کمتر کند و تفاوت CE و دقت را بررسی کند.')
    base = base.replace('در بازبینی نهایی، ده آزمون بررسی صحت پیاده‌سازی، ۱۶ خروجی گزارش و اتصال آن‌ها به منابع تأیید شد.',
        'در بازبینی گزارش اولیه، ده آزمون بررسی صحت پیاده‌سازی و ۱۶ خروجی تأیید شد. آزمایش تغییر ترتیب سپس با ۱۱ آزمون قراردادی اجرا و با ۱۱ آزمون نهایی‌ساز، ۱۶۵۶ shard و ۳۳۱۶ خروجی احرازشده تکمیل شد. شکست اولیهٔ نوشتن فایل حجیم، شکست serialization بود و با نهایی‌سازی کم‌حافظه از همان پیش‌بینی‌ها رفع شد؛ استنتاج عصبی تکرار نشد.')
    conclusion = '\n\nیافتهٔ افزودهٔ این نسخه آن است که حفظ تعداد رخداد هر کانال، برای حفظ عملکرد روی توالی جابه‌جاشده کافی نیست. از سوی دیگر، نتایج نسبی جایگشت به معیار، پهنا و بذر وابسته‌اند. شواهد توصیفیِ مثبت برای LT-DTH در دو پهنای SHD* یا AMT در یک پهنا، دامنهٔ مشخص دارند؛ در SSC جهت بذرها یکسان نیست. بنابراین نتیجهٔ پژوهش، مشخص‌کردن شرایط و محدودیت‌هاست، نه اعلام برندهٔ عمومی. هیچ بازهٔ اطمینان یا آزمون معنی‌داری تازه برای جایگشت از SD سه بذر استنتاج نمی‌شود.\n\n'
    base = base.replace('## جمع‌بندی، حدود تکمیل و پیشنهاد برای ادامه\n\n', '## جمع‌بندی، حدود تکمیل و پیشنهاد برای ادامه' + conclusion)
    ce_rows = [[('SHD*' if r['dataset'] == 'SHD' else 'SSC'), PAIRS[r['pair']], r['width'],
                metric(r, 'permuted_parent_loss'), metric(r, 'permuted_variant_loss')] for r in rows]
    appendix = '## پیوست تکمیلی ـ CE مطلق پس از تغییر ترتیب\n\nمقادیر زیر مستقیماً از خلاصهٔ کامل ذخیره‌شده نقل شده‌اند؛ واحد، زیان نظارت‌شدهٔ CE است. این مقیاس‌ها به تجمیع مختص مجموعه‌داده وابسته‌اند و نباید میان SHD* و SSC در یک میانگین مشترک ادغام شوند.\n'
    appendix += table(['داده', 'نسخه / والد', 'پهنا؛ فریم', 'CE والد؛ میانگین ± SD', 'CE نسخه؛ میانگین ± SD'], ce_rows)
    base = base.replace('## منابع و شواهد پروژه', appendix + '## منابع و شواهد پروژه')
    base = base.replace('## منابع و شواهد پروژه\n\n', '## منابع و شواهد پروژه\n\n- [خلاصهٔ کامل تغییر ترتیب](results/experiments/adaptation_temporal_permutation_finalized_v1/SUMMARY.json)، [ledger تکمیل](results/experiments/adaptation_temporal_permutation_finalized_v1/COMPLETE.json)، [بازبینی تأییدشده](results/experiments/adaptation_temporal_permutation_finalized_v1/POST_RUN_REVIEW.md) و [نمایهٔ ردیف‌های زوجی](results/experiments/adaptation_temporal_permutation_finalized_v1/PAIRED_RESULTS_INDEX.json).\n')
    visible = re.sub(r'\[([^\]]*)\]\([^)]*\)', r'\1', base)
    assert not re.search(r'استاد|supervisor|guideline|کاربر', visible, re.I)
    assert len(re.findall(r'^## بخش ', base, re.M)) == 4
    for name in ['supervisor-guideline-report-fa.md', 'research-report-fa.md']:
        (ROOT / name).write_text(base, encoding='utf-8')
    from scripts.export_research_report_docx import export
    from docx import Document
    word_path = ROOT / 'supervisor-guideline-report-fa.docx'
    export(ROOT / 'supervisor-guideline-report-fa.md', word_path)
    word = Document(word_path)
    for paragraph in word.paragraphs:
        if paragraph.style.name.startswith('Heading') and (
                paragraph.text.startswith('بخش ') or paragraph.text.startswith('جمع‌بندی')):
            paragraph.paragraph_format.page_break_before = True
    word.save(word_path)
    shutil.copy2(word_path, ROOT / 'research-report-fa.docx')
    record = dict(report_date_jalali='1405-08-30', historical_path_index=archived,
        inputs={portable_path(RESULTS / n): sha(RESULTS / n) for n in
            ['SUMMARY.json', 'COMPLETE.json', 'POST_RUN_REVIEW.json']},
        numerical_policy='Copy saved means, sample SDs and per-seed metrics; percent display scales accuracy by 100. No new statistics.',
        scientific_execution=False, source=portable_path(ROOT / 'supervisor-guideline-report-fa.md'), source_sha256=sha(ROOT / 'supervisor-guideline-report-fa.md'))
    (EXPORT / 'REVISION.json').write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('Revised four-section Persian source; archived prior reports; copied 24 saved full-validation groups.')


if __name__ == '__main__':
    main()
