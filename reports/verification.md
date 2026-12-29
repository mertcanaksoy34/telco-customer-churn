# Project Delivery and Verification

**Status** `FINAL_CANDIDATE_READY_FOR_REVIEW`

## Final Review Remediation

- Checked the service rules on all 7,043 rows before adding API validators. The 682 customers without phone service and 1,526 without internet service had the expected dependent values. The validation checks both directions of each relationship.
- Shared the category definitions between CSV validation and the API. Retained missing-value handling, one-hot encoding behavior, and feature order.
- Enforced the API ranges of 0–1,200 integer months and 0–1,000,000 for finite charges. Invalid numeric and service inputs return field-specific validation messages. HTTP 400 is possible when the JSON parser rejects a token before validation.
- Replayed the five development folds with the recorded CatBoost configuration to recover OOF predictions. The original pooled OOF metrics, confusion matrix, and mean fold AP matched. The replay bypassed Optuna, final model fitting, and holdout scoring. It wrote the [development contract error table](development_contract_oof_errors.csv) at the existing global cutoff.
- Added the model summary, architecture diagram, and inline evaluation plots to the README. The IBM-published CSV and the local file match record for record in the same order. [Dataset source and checksums](../data/README.md).

### Final Regression Checks

| Check | Result |
| --- | --- |
| Python dependencies and tests | `pip check` passed and 62 tests passed on Windows. The same 62 tests passed with dependency checks in a local Linux container using synthetic fixtures. Both runs emitted third-party deprecation warnings. |
| Notebooks | All three ran from clean kernels in an isolated copy. The modeling notebook includes the development contract table. The existing SHAP importance values were reproduced. |
| Real-data prediction behavior | The 7,043 API-validated customer rows, including 11 null total charges, had identical transformed features, predicted classes, and probabilities compared with the previous review package's code. |
| Existing experiment results | The CatBoost artifact hash, configuration, and threshold matched the previous run. The saved model reproduced the published holdout metrics and confusion matrix. The 13 earlier experiment report files matched the previous review ZIP byte for byte. |
| Native and Docker API | Health, prediction, and Swagger returned HTTP 200. Contradictory phone and internet fields, NaN, an overflowing charge, and a 400-digit tenure returned HTTP 422. The Docker image built and the non-root container became healthy with the artifact mounted read-only. |
| Hosted CI | The GitHub Actions workflow is configured. The current candidate was verified locally on Windows and Linux. A GitHub-hosted run remains pending. |

Development OOF recall at the frozen cutoff was 81.15% for month-to-month, 3.85% for one-year, and 0% for two-year contracts. The two-year group had 39 actual positives and zero predicted positives, so its precision is undefined. The holdout had zero recall across the 45 fixed-term churners. These group results describe performance at the shared cutoff.

## Original Project Work

- Audited the original repository and CSV. The existing EDA notebook contained an unfinished analysis of churn relationships, a raw row preview, and observations based on the full dataset. The notebook keeps its numbered structure and existing analysis while moving feature-to-churn comparisons to the development partition. The new sections cover online security, household and streaming features, and numerical correlations.
- Added a shared preprocessing pipeline, seven candidate classifiers, two seeded 12-trial Optuna studies, development-only threshold selection, final evaluation, and SHAP analysis.
- Added the FastAPI service, dataset-independent tests, GitHub Actions workflow, Docker image definition, and English usage documentation.

## Files

- Updated `notebooks/01_eda.ipynb`, `README.md`, `data/README.md`, `requirements.txt`, and `.gitignore`.
- Added `notebooks/02_modeling.ipynb`, `notebooks/03_model_explainability.ipynb`, `src/`, `api/`, `tests/`, `requirements-dev.txt`, `.github/workflows/tests.yml`, `Dockerfile`, `.dockerignore`, and the result tables and plots in `reports/`.
- Generated the fitted `models/churn.joblib` locally. Git and the Docker build context exclude it and the raw CSV.

## Results

The supplied CSV has 7,043 rows, 21 columns, 1,869 churners, and zero duplicate customer IDs. The 11 blank charges are on zero-tenure rows. The shared split uses seed 42 and reserves 1,409 customers for holdout evaluation.

Tuned CatBoost achieved 0.6655 mean development AP. Optuna selected 100 iterations, depth 4, learning rate 0.06137, and L2 leaf regularization 3.47665. The threshold of 0.3352 maximized development out-of-fold F1. The holdout results were AP 0.6736, ROC-AUC 0.8483, F1 0.6415, precision 0.5738, recall 0.7273, and accuracy 0.7842. Logistic regression reached AP 0.6604 and F1 0.5698 at its 0.50 cutoff.

CatBoost found 272 of the 374 holdout churners and flagged 202 non-churners. At a 0.50 cutoff it found 182 churners and flagged 102 non-churners. The selected cutoff missed all 45 churners on fixed-term contracts in this holdout. [Model scores, confusion matrices, and classification reports](evaluation.json), [error analysis](holdout_errors.csv).

## Original Project Checks

| Check | Result |
| --- | --- |
| Python environment | Fresh Python 3.13 virtual environment and `pip check` passed. |
| Notebooks | EDA, modeling, and explainability ran from clean kernels on the supplied CSV and its model or reports. SHAP additivity and agreement with the pipeline passed. |
| Training reproducibility | A separate development-only run reproduced the selected configuration, CV AP, threshold, and probabilities for 64 development customers. |
| Pytest | 30 passed on Windows and 30 passed in a Linux container without the raw dataset or trained artifact. Third-party deprecation warnings were reported. |
| Model and API | The real artifact loaded on Windows and Linux. Health, prediction, and Swagger returned HTTP 200. An invalid request returned HTTP 422. The example prediction matched across both environments. |
| Docker | The image built successfully. The non-root container passed its health check and served predictions with the trained artifact mounted read-only. |
| GitHub Actions | Workflow syntax was checked and its installation and test commands passed on Linux. The hosted run awaits a push or pull request. |
| Git and data | The working EDA outputs contain no customer IDs. The previous committed notebook contains a five-customer preview. Commit history and the Git index were preserved. |

The Optuna parameter round-trip test covers the XGBoost estimator-count naming issue discovered during verification. The corrected development selection run produced the published results.

## Reproduce the Project

Use Python 3.13 from the repository root with the CSV in `data/telco_customer_churn.csv`.

```bash
python -m pip install -r requirements-dev.txt
python -m src.train
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=240 notebooks/01_eda.ipynb notebooks/02_modeling.ipynb notebooks/03_model_explainability.ipynb
python -m pytest -q
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

[Environment setup and Docker commands](../README.md).
