# Study 2 development reproduction and review

**retrospective, field-availability assumption**

Use the pinned Python 3.12 environment and the approved local snapshot and Phase 2 artifacts.
The CLI reads these inputs at their standard paths and checks the exact approved fingerprints.
If the three Phase 2 CSVs are missing, use the [scratch preparation commands](reproduction.md#prepare-scratch-inputs).
Place copies of the generated Phase 2 CSVs in `data/processed/` in a separate local checkout with
the approved snapshot and the committed Phase 2 summary. The existing local artifacts can stay in
place.
The development CLI verifies the frozen methodology and Study 1 fingerprints, then reads outcomes
only for the two approved development folds. It validates both assignments against Study 1
before fitting and checks the required 2022 H1 Set A Ridge reproduction before using frozen
matched scores.

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m src.study2_development --output-dir local/study2/reproduction
```

Choose an unused output directory and compare its metrics and specification with the saved
development artifacts. The development CLI loads only development outcomes. Start with the
[consolidated processing-time notebook](../notebooks/01_permit_processing_time.ipynb). The
[original development notebook](https://github.com/rihua-tech/permit-processing-analytics/blob/0739d07416af7de62c2013463bc75c7174fe37b6/notebooks/study2_permit_attributes.ipynb) remains available
as the detailed research record.

## Protected evaluator

The one-time 2024 H2 authorization is consumed. Use the saved results for inspection.
The local authorization, predictions, and attempt receipt are Git-ignored. The test suite
exercises the evaluator with synthetic fixtures.
[Study 2 final report and evaluation provenance](../reports/study2/final_report.md)
