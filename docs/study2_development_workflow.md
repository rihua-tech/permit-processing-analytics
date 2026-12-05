# Study 2 development reproduction and review

**retrospective, field-availability assumption**

Study 2 development reproduction requires **Python 3.12.10** exactly, as recorded in the
[frozen Study 1 development metrics](../reports/phase3_development_metrics.json). Activate the
environment with the pinned dependencies and run this preflight from the repository root:

```powershell
python --version
```

The expected output is `Python 3.12.10`. Another Python patch version can fail the frozen
dependency-version check even when the package pins match. See the
[environment setup](reproduction.md#prepare-scratch-inputs) if the version differs.

The CLI checks the exact approved fingerprints for the local snapshot and Phase 2 artifacts.
If the Phase 2 CSVs are missing, run the [scratch preparation commands](reproduction.md#prepare-scratch-inputs)
in a separate local checkout with the approved snapshot. Copy the three CSVs from that checkout's
scratch output directory into its Git-ignored `data/processed/` directory.

| Scratch source | Destination in the isolated checkout |
|---|---|
| `$run/processed/phase2_feature_set_a.csv` | `data/processed/phase2_feature_set_a.csv` |
| `$run/processed/phase2_feature_metadata.csv` | `data/processed/phase2_feature_metadata.csv` |
| `$run/processed/phase2_temporal_split_assignments.csv` | `data/processed/phase2_temporal_split_assignments.csv` |

Leave the committed `reports/phase2_feature_summary.json` and all frozen official artifacts
unchanged. Keep the scratch summary under `$run` and leave existing canonical local files in place.

The development CLI verifies the frozen methodology and Study 1 fingerprints, then reads outcomes
only for the two approved development folds. It validates both assignments against Study 1
before fitting and checks the required 2022 H1 Set A Ridge reproduction before using frozen
matched scores.

From the repository root in PowerShell:

```powershell
python -m src.study2_development --output-dir local/study2/reproduction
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
