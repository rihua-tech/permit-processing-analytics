# Reproducing development and inspecting saved results

Start with [permit processing time](../notebooks/01_permit_processing_time.ipynb) or
[weekly workload forecasting](../notebooks/02_weekly_workload_forecasting.ipynb). Both notebooks
display approved aggregate results and figures. Their presentation cells run with the pinned
Python environment from the repository root or the `notebooks/` directory. You do not need the
raw snapshot or private predictions. See the [README](../README.md#reports--notebooks) for reports.

## Original notebooks

The six original notebooks are preserved in the published Git commit
`0739d07416af7de62c2013463bc75c7174fe37b6`. These permanent links open their saved research
records, including the original outputs.

| Research record | Original notebooks |
|---|---|
| Cleaning and EDA | [Executed analysis](https://github.com/rihua-tech/permit-processing-analytics/blob/0739d07416af7de62c2013463bc75c7174fe37b6/notebooks/phase1_cleaning_eda.ipynb) |
| Study 1 regression | [Development and protected evaluation](https://github.com/rihua-tech/permit-processing-analytics/blob/0739d07416af7de62c2013463bc75c7174fe37b6/notebooks/phase3_regression.ipynb) |
| Study 2 regression | [Development](https://github.com/rihua-tech/permit-processing-analytics/blob/0739d07416af7de62c2013463bc75c7174fe37b6/notebooks/study2_permit_attributes.ipynb) · [Holdout](https://github.com/rihua-tech/permit-processing-analytics/blob/0739d07416af7de62c2013463bc75c7174fe37b6/notebooks/study2_final_evaluation.ipynb) |
| Forecasting | [Development](https://github.com/rihua-tech/permit-processing-analytics/blob/0739d07416af7de62c2013463bc75c7174fe37b6/notebooks/phase4_forecasting.ipynb) · [Final backtest](https://github.com/rihua-tech/permit-processing-analytics/blob/0739d07416af7de62c2013463bc75c7174fe37b6/notebooks/phase4_final_evaluation.ipynb) |

Inspect the originals as saved. The original cleaning and EDA notebook writes official figures
when executed, and the original forecasting development notebook reads local saved predictions.
For new development reproduction, use the scratch commands below.

## Before running anything

- Use the [pinned dependencies](../requirements.txt). Study 2 development reproduction requires Python 3.12.10 exactly, as recorded in the [frozen Study 1 development metrics](../reports/phase3_development_metrics.json).
- Use the exact approved, read-only snapshot at `data/raw/Building_Permits_20261202.csv`. A fresh download can differ in size, schema, or SHA-256. The audit and cleaning check the snapshot fingerprint, schema, date parsing, and unique permit numbers. Preparation reconciles against the approved summaries. [Snapshot details](../data/README.md)
- Use fresh Git-ignored scratch paths under `local/` each time. Keep raw and processed data, private predictions, authorization records, attempt receipts, and local reference materials outside Git.
- The Study 1 protected 2025 H1 test, Study 2 retrospective 2024 H2 holdout, and 2025 forecasting backtest each consumed a one-time authorization. Use the saved results. Any retry requires separate review and fresh, explicit Project Owner authorization. Preserve the frozen official reports, configurations, metrics, and local records.

## Prepare scratch inputs

From the repository root in PowerShell, set `$python31210` to the full path of your installed
Python 3.12.10 executable. Check that executable before creating a new virtual environment.

```powershell
$python31210 = "C:\path\to\Python312\python.exe"
if ((& $python31210 --version) -ne "Python 3.12.10") {
  throw "Select the Python 3.12.10 executable by its full path."
}
& $python31210 -m venv .venv
if ($LASTEXITCODE -ne 0) { throw "Virtual environment creation failed." }
```

Activate the new or existing virtual environment and check its interpreter.

```powershell
.\.venv\Scripts\Activate.ps1
python --version
```

The expected output is `Python 3.12.10`. Another Python patch version can fail the frozen
dependency-version check for Study 2 even when the package pins match. If the version differs,
use a virtual environment created with Python 3.12.10 before proceeding.

Install the pinned packages if needed. If they are already installed, start at `$run`. Replace
the sample run name with a fresh directory.

```powershell
python -m pip install -r requirements.txt

$run = "local/reproductions/run-01"
$snapshot = "data/raw/Building_Permits_20261202.csv"
python audit/phase0_audit.py $snapshot --output-dir "$run/audit"
python -m src.phase1_cleaning $snapshot `
  --output-dir "$run/interim" --summary-path "$run/phase1_cleaning_summary.json"
python -m src.phase2_features $snapshot `
  --output-dir "$run/processed" --summary-path "$run/phase2_feature_summary.json"
```

Phase 2 already writes temporal split assignments. The committed summaries remain the reference for the preparation checks.

## Reproduce development locally

Study 1 regression and forecasting read the scratch inputs above and write every output under the same run directory.

```powershell
python -m src.phase3_regression `
  --phase2-summary "$run/phase2_feature_summary.json" `
  --features "$run/processed/phase2_feature_set_a.csv" `
  --metadata "$run/processed/phase2_feature_metadata.csv" `
  --assignments "$run/processed/phase2_temporal_split_assignments.csv" `
  --metrics-output "$run/study1/development_metrics.json" `
  --selection-output "$run/study1/model_selection.json" `
  --report-output "$run/study1/regression_report.md" `
  --figure-dir "$run/study1/figures"

python -m src.phase4_forecasting `
  --phase1-summary "$run/phase1_cleaning_summary.json" `
  --cleaned-events "$run/interim/phase1_cleaned_events.csv" `
  --metrics-output "$run/forecasting/development_metrics.json" `
  --selection-output "$run/forecasting/model_selection.json" `
  --comparison-output "$run/forecasting/model_comparison.md" `
  --report-output "$run/forecasting/development_report.md" `
  --figure-output "$run/forecasting/actual_vs_predicted.png" `
  --predictions-output "$run/forecasting/development_predictions.csv"
```

Study 2 reads the approved Phase 2 inputs at their standard paths and checks their exact fingerprints. Its development CLI accepts a separate output directory. [Study 2 development instructions](study2_development_workflow.md)

## Regenerate presentation outputs from saved artifacts

**Owner-local only.** Study 2 business-summary regeneration requires the approved Git-ignored
snapshot and Phase 2 inputs at their standard paths, plus the saved holdout predictions,
authorization record, and attempt receipt under `local/study2/`. The command uses saved
results without fitting a model. External readers can inspect the
[committed aggregate report and figures](../reports/study2/business_insights.md) directly.

Use fresh aggregate and private-example paths. The examples destination must be under `local/study2/`.

```powershell
python -m src.study2_business_insights `
  --output-dir "$run/study2-business" `
  --examples "local/study2/reproductions/run-01/examples.csv"
```

The official reports and figures are already saved. Avoid default reporting destinations that overwrite official files.

### Render the executive decision brief

The [decision brief generator](../reports/generate_decision_brief.py) reads the
[Markdown brief](../reports/decision_brief.md) and uses ReportLab. For the approved typography,
use the static `FiraSans-Regular.ttf`, `FiraSans-Medium.ttf`, and `FiraSans-SemiBold.ttf`
files from the [Fira Sans font directory](https://github.com/google/fonts/tree/main/ofl/firasans).
Keep the three files together. Set `BRIEF_FONT_DIR` to that folder, or install the fonts in
a standard user or system font directory on Windows or Linux. On Linux, the user font
directory is `$XDG_DATA_HOME/fonts` or `~/.local/share/fonts` by default.

The generator embeds the three Fira Sans faces when it finds them. Without a complete
installation, it prints a notice and uses the PDF standard Helvetica and Helvetica-Bold
fonts. The fallback is supplied by the PDF viewer and may wrap text differently.
An explicitly configured `BRIEF_FONT_DIR` must contain all three files.

This PowerShell example writes a scratch copy from the repository root.

```powershell
$env:BRIEF_FONT_DIR = "C:\path\to\firasans"
New-Item -ItemType Directory -Force -Path tmp/pdfs | Out-Null
python reports/generate_decision_brief.py --output tmp/pdfs/decision_brief.pdf
```

When replacing the published brief, copy the same generated file to
`reports/decision_brief.pdf` and to the local root-level `decision_brief.pdf`.

## Quality checks

```powershell
python -m ruff check .
python -m ruff format --check .
python -m pytest -q
git diff --check
```

CI runs Ruff and pytest with synthetic fixtures. It requires no local snapshot or protected evaluation.
