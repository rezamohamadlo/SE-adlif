# Persian research report presentation export — 30 Aban 1405

Reviewed presentation: [PDF](../../../supervisor-guideline-report-fa.pdf),
[Word](../../../research-report-fa.docx),
[Markdown source](../../../supervisor-guideline-report-fa.md).
The research-report-fa Markdown copy has the same source text.

The current [supervisor Word](../../../supervisor-guideline-report-fa.docx) and
[fourth report](../../../fourth_report.docx) are later editorial variants. Their
paragraph text and embedded images match each other, but differ from the reviewed
Word file. Their scientific content has not been reverified here.

The four main sections follow the requested reporting structure: model/parent
performance and costs; temporal-feature and input-pattern figures; feature/benefit
statistics; controlled experiments and hypothesis assessment. The report includes
all 24 saved full-validation temporal-permutation groups, individual seed effects,
absolute accuracy/CE, and the explicit ECG permutation blocker. Positive relative
loss benefit is distinguished from absolute performance and causal claims.

Presentation only: no inference, training, tests, fitting, bootstrap or new seed
aggregation was executed. New plots render previously saved means, sample SDs
and individual-seed values. Accuracy is displayed as percent. Existing scientific
result packages and their completed manifests remain unchanged.

REVIEW.json preserves the original artifact/source hashes and document checks;
its supervisor Word hash identifies the earlier reviewed version still available
as research-report-fa.docx. [CURRENT_ARTIFACTS.json](CURRENT_ARTIFACTS.json) records
the current file hashes and distinguishes the later editorial variants.
REVISION.json records the input summaries and historical path index. EXPORT.json
records PDF font embedding, image identities and source hash. print.html is the
self-contained print companion. Contact sheets are presentation-review artifacts.
Historical originals are retained under reports/archive/2026-11-21-temporal-permutation-report-revision/.

To reproduce the reviewed presentation from the archived original and saved results:

```powershell
.\.venv\Scripts\python.exe -m scripts.rebuild_persian_research_report
.\.venv\Scripts\python.exe -m scripts.export_research_report_pdf
```

The rewriter preserves the archived originals, updates both source copies and
both Word copies (overwriting the later supervisor Word variant), and plots only
saved summary values. It does not reproduce the later editorial variants.
The PDF command overwrites
the current report PDF and presentation export evidence, outside frozen results.
