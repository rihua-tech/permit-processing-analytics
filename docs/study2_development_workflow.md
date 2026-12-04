# Study 2 development reproduction and review

**retrospective, field-availability assumption**

Use the pinned Python 3.12 environment and the approved local snapshot and Phase 2 artifacts.
The development CLI verifies the frozen methodology and Study 1 fingerprints, then reads outcomes
only for the two approved development folds. It validates both assignments against Study 1
before fitting and checks the required 2022 H1 Set A Ridge reproduction before using frozen
matched scores.

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m src.study2_development --output-dir local/study2/reproduction
```

Choose an unused directory for each reproduction. The default directory is `reports/study2/`.
Existing outputs are protected from overwrites. Compare the saved metrics and specification
with the official development artifacts. Neither command loads holdout outcomes.

The executed notebook renders the saved tables and figures without fitting models. To refresh
its presentation using the project's Python 3.12 kernel:

```powershell
.\.venv\Scripts\python.exe -m ipykernel install --sys-prefix --name permit-processing-312
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\jupyter-execute.exe notebooks/study2_permit_attributes.ipynb --inplace --timeout=180 --kernel_name=permit-processing-312
```

## Protected evaluator

The 2024 H2 holdout is unauthorized. Tests exercise the one-time evaluator with synthetic
fixtures. Independent development review and separate Project Owner authorization are required
before using it with the protected cohort.

The future, Git-ignored `local/study2/holdout_authorization.json` must include `authorized=true`,
`owner`, an ISO `approval_date`, `independent_development_review`, and
`one_time_scope="study2_2024_h2_one_time"`. A selected ML model requires
`permutation_diagnostic_scoring=true` in that record.

The `fingerprints` mapping binds `approved_amendment`, `candidate_configuration`,
`split_definition`, `selection_specification`, `input_artifacts`, `evaluator_entry_point`,
and `evaluator_project_helper_modules` to exact SHA-256 values. Use the approved selection
file's SHA-256 for `selection_specification`. It records the remaining hashes and dependency
versions. The split digest is the SHA-256 of the configuration's `temporal` mapping serialized
as UTF-8 JSON with sorted keys and compact separators. Input artifact hashes are keyed by
the SHA-256 fields in the saved input manifest. The evaluator entry point and every project
helper have separate source fingerprints.

After authorization and fingerprint checks, the evaluator must reserve the local attempt receipt
before loading any protected outcomes. A prior receipt or output blocks retry. It fits and
scores the selected model and two prespecified baselines once per distinct specification.
An explicitly authorized ML importance analysis uses the fixed model, 10 repeats per original
predictor, and aggregate MAE increases only. Predictions and the receipt remain local.
