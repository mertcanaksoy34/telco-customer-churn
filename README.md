# Telco Churn Prediction

[![Tests](https://github.com/mertcanaksoy34/telco-customer-churn/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/mertcanaksoy34/telco-customer-churn/actions/workflows/tests.yml)

## Project Overview

An end-to-end machine learning project for predicting customer churn in a telecommunications company. It covers exploratory analysis, reproducible training, holdout evaluation, model explanations, and a local prediction API.

Tuned CatBoost achieved **0.6736 average precision**, **0.8483 ROC-AUC**, and **0.6415 F1** on 1,409 holdout customers at a threshold of **0.3352**. It found 272 of 374 churners overall and missed all 45 churners with one- or two-year contracts. [Holdout results](#final-results).

## Business Problem

A retention team can use churn scores to prioritize customers for review. A false positive uses outreach capacity on a customer who would have stayed. A false negative leaves a customer who churns outside the outreach list. The project uses development F1 to balance precision and recall in the absence of campaign costs or capacity data.

## Dataset

The IBM Telco Customer Churn sample contains 7,043 customers and 21 columns. Of these, 1,869 customers (26.54%) churned. The local CSV records match the IBM-published file in order. Place your copy at `data/telco_customer_churn.csv`. [IBM source CSV](https://github.com/IBM-Labs/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv), [dataset instructions and SHA-256](data/README.md).

## Project Architecture

```mermaid
flowchart LR
    CSV[Telco CSV] --> Split[Stratified split]
    Split --> Dev[Development data]
    Split --> Holdout[Holdout data]
    Dev --> Select[Fold-local preprocessing, model and threshold selection]
    Select --> Fit[Fitted pipeline and frozen threshold]
    Fit --> Evaluation[Final evaluation]
    Holdout --> Evaluation
    Fit --> API[FastAPI]
```

## Exploratory Data Analysis

The [EDA notebook](notebooks/01_eda.ipynb) checks data quality and describes the dataset. Feature comparisons with churn use the development partition and show customer counts and rates. There were no duplicate rows or customer IDs. All 11 blank `TotalCharges` values belonged to zero-tenure customers. The preprocessing rule fills those with zero under the assumption that these customers had yet to accumulate charges.

## Methodology

1. Sort by `customerID`, then make an 80/20 split stratified on `Churn` with seed 42. The development set contains 5,634 customers and the holdout contains 1,409.
2. Encode `Churn` as 0/1 and exclude customer IDs from the feature matrix. Learn numerical medians, categorical modes, and one-hot categories within each training fold. Scale numerical inputs for logistic regression. Use the 19 supplied features, with no additional derived predictors.
3. Compare seven classifiers on the same five stratified folds. Use mean average precision (AP) for ranking because churn is the minority class. A majority-class classifier can achieve about 73% accuracy while identifying zero churners.
4. Run 12 seeded Optuna trials each for the two highest-ranked eligible defaults. The tuned and untuned configurations remain eligible for final selection by development AP.
5. Select the cutoff that maximizes F1 on the winning configuration's development out-of-fold probabilities. Refit on the full development set. Score the holdout with the frozen model and cutoff, with dummy and logistic baselines for comparison.

## Model Comparison

These are development cross-validation results. Fit time is the mean per fold and includes preprocessing.

| Model | Variant | Mean AP | SD AP | ROC-AUC | Fit seconds |
| --- | --- | ---: | ---: | ---: | ---: |
| CatBoost | tuned | 0.6655 | 0.0463 | 0.8487 | 0.2883 |
| XGBoost | tuned | 0.6638 | 0.0426 | 0.8481 | 0.1485 |
| CatBoost | default | 0.6574 | 0.0491 | 0.8462 | 0.8478 |
| XGBoost | default | 0.6548 | 0.0486 | 0.8454 | 0.1732 |
| Gradient Boosting | default | 0.6528 | 0.0457 | 0.8452 | 0.7657 |
| Logistic Regression | default | 0.6520 | 0.0493 | 0.8451 | 0.1111 |
| LightGBM | default | 0.6390 | 0.0469 | 0.8354 | 0.2646 |
| Random Forest | default | 0.6078 | 0.0466 | 0.8179 | 1.0685 |
| Dummy (most frequent) | default | 0.2654 | 0.0001 | 0.5000 | 0.0742 |

Logistic regression is a compact baseline with inspectable coefficients. Random forest and the boosting models can capture nonlinear interactions. The tree ensembles cost more to fit and benefit from a separate explanation step. Fit and batch prediction timings for this run are available alongside all six metrics. [Modeling notebook](notebooks/02_modeling.ipynb), [complete comparison](reports/model_comparison.csv), [Optuna trial log](reports/optuna_trials.csv).

## Final Results

**CatBoost (tuned)** was selected by development AP. Its classification threshold is **0.3352**. The holdout includes 374 churners out of 1,409 customers.

| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy (most frequent) | 0.5000 | 0.7346 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.2654 |
| Logistic Regression | 0.5000 | 0.7921 | 0.6319 | 0.5187 | 0.5698 | 0.8431 | 0.6604 |
| CatBoost | 0.3352 | 0.7842 | 0.5738 | 0.7273 | 0.6415 | 0.8483 | 0.6736 |
| CatBoost at 0.50 | 0.5000 | 0.7913 | 0.6408 | 0.4866 | 0.5532 | 0.8483 | 0.6736 |

CatBoost improved holdout AP by 0.0132 over logistic regression. The selected threshold identified 272 churners, flagged 202 non-churners, and missed 102 churners. At 0.50 the same model found 182 churners and flagged 102 non-churners. Logistic regression had higher F1 at the common 0.50 threshold. The selected cutoff missed all 45 churners with one- or two-year contracts in this holdout.

[Classification reports and exact values](reports/evaluation.json), [ROC curve](reports/roc_curve.png), [precision–recall curve](reports/precision_recall_curve.png), [confusion matrices](reports/confusion_matrix.png), [development threshold analysis](reports/threshold_analysis.png), [holdout error slices](reports/holdout_errors.csv).

![Holdout precision–recall curves for logistic regression and CatBoost](reports/precision_recall_curve.png)

![Holdout confusion matrices at the baseline and selected cutoffs](reports/confusion_matrix.png)

The [development contract error table](reports/development_contract_oof_errors.csv) applies the same frozen global cutoff to the recorded out-of-fold configuration. Precision is blank when a group has zero predicted positives. Recall across groups should be read with the actual churn counts, especially for fixed-term contracts.

## Key Findings

- Development churn rates were 42.84% for month-to-month customers and 2.87% for two-year contracts. The first six months of tenure had a 52.73% churn rate, compared with 6.74% at 61–72 months.
- Fiber optic customers and customers using electronic checks had churn rates of 41.60% and 45.55%, respectively. Customers who churned had higher median monthly charges and lower median accumulated charges.
- The largest mean absolute SHAP contributions came from tenure, Contract, and InternetService. The [explainability notebook](notebooks/03_model_explainability.ipynb) explains two example predictions and checks that contributions add up to the model output. [SHAP summary](reports/shap_summary.png), [feature importance](reports/shap_importance.csv).

## Project Structure

| Path | Purpose |
| --- | --- |
| `notebooks/` | EDA, model comparison and evaluation, and SHAP analysis |
| `src/preprocessing.py` | CSV validation, common split, and preprocessing pipeline |
| `src/train.py`, `src/evaluate.py` | Training, tuning, threshold selection, and evaluation |
| `src/predict.py`, `api/` | Model persistence, validated prediction, and FastAPI |
| `data/`, `models/` | Local dataset and model artifact |
| `reports/` | Result tables, figures, and verification notes |
| `tests/`, `.github/workflows/tests.yml` | Dataset-independent tests and GitHub Actions workflow |
| `Dockerfile`, `.dockerignore` | Local API image and restricted build context |

## Installation

Use Python 3.13 and run commands from the repository root.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
```

On Linux, use `python3.13 -m venv .venv` and `source .venv/bin/activate`. For serving the published CatBoost artifact, `requirements.txt` installs the runtime packages. LightGBM is installed by the development requirements for model comparison. A LightGBM artifact needs an environment with that package installed. Verification used Windows and a Linux x86-64 container.

## Training

```bash
python -m src.train
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=240 notebooks/01_eda.ipynb notebooks/02_modeling.ipynb notebooks/03_model_explainability.ipynb
```

Training saves `models/churn.joblib` and writes evaluation outputs to `reports/`. Use `python -m src.train --help` for alternative dataset, model, and report paths. Running the explainability notebook writes the SHAP figures and tables. Use `python -m jupyterlab` for interactive analysis. Pickle-based model artifacts should come from your own training run or a trusted local source.

Run `python -m src.development_analysis` to regenerate the contract error table from the recorded development folds and configuration. The command checks the recorded OOF results and writes the aggregate segment table.

## Local API Usage

```bash
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Open [Swagger UI](http://127.0.0.1:8000/docs). `GET /health` returns the loaded model and readiness status. Startup requires a compatible fitted artifact. Override its path with the `CHURN_MODEL_PATH` environment variable.

`POST /predict` requires all 19 features. `TotalCharges` also accepts `null`. The CSV loader and API use the same category definitions. When phone service is absent, `MultipleLines` must be `No phone service`. When internet service is absent, each internet add-on must be `No internet service`. With an active service, the corresponding line or add-on fields use `Yes` or `No`.

The API accepts integer tenure from 0 to 1,200 months and finite numeric charges from 0 to 1,000,000 in dataset units. These are broad per-customer serving limits that bound numeric magnitude before inference. They allow values above the observed sample maxima. Model performance outside the observed ranges is unmeasured. Schema violations return HTTP 422 with field details. The JSON parser can return HTTP 400 for numbers with more digits than it can accept.

Example `POST /predict` request using an illustrative customer profile.

```json
{
  "tenure": 3,
  "MonthlyCharges": 75,
  "TotalCharges": 225,
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "No",
  "Dependents": "No",
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "Fiber optic",
  "OnlineSecurity": "No",
  "OnlineBackup": "No",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "Yes",
  "StreamingMovies": "No",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check"
}
```

Response from the saved model.

```json
{
  "predicted_class": "Yes",
  "churn_probability": 0.7327063521999361,
  "classification_threshold": 0.3351885295772667
}
```

## Docker Usage

Train the model first. The container reads the model from a read-only mount and exposes the API on localhost.

```powershell
docker build -t telco-churn-local:review .
docker run --rm -p 127.0.0.1:8000:8000 --mount "type=bind,source=$PWD/models,target=/models,readonly" telco-churn-local:review
```

The same double-quoted mount works in common POSIX shells from the project root. The image uses Python 3.13, runs as a non-root user, and checks `/health`. The build context excludes the dataset and model artifacts.

## Testing

```bash
python -m pip check
python -m pytest -q
```

The GitHub Actions workflow runs on pushes and pull requests. On the published commit `a064594`, dependency installation and `pip check` passed, and all 62 tests passed on GitHub. The test suite uses synthetic fixtures. [Hosted test run](https://github.com/mertcanaksoy34/telco-customer-churn/actions/runs/52489646731), [local verification history](reports/verification.md).

## Limitations

- The dataset is a single snapshot. A random holdout estimates performance on similar customers. The prediction horizon and availability of each feature before a live intervention are unknown.
- Model and threshold selection share development folds. Development scores can be optimistic, and holdout differences are estimates from one split.
- The output is a model probability estimate without separate calibration. The threshold lacks campaign costs and outreach-capacity input.
- SHAP describes model behavior under the sampled background. Independent masking can create unusual feature combinations and correlated features can share attribution. The data cannot establish which interventions would prevent churn.
- LightGBM is used only for development model comparisons. Pillow is a transitive dependency. Neither advisory has a verified safe PyPI release. Load model artifacts only from trusted sources. [LightGBM advisory](https://github.com/advisories/GHSA-fhjh-xqqj-cjf5), [Pillow advisory](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9).

## Future Improvements

- Define a prediction horizon and test on a later customer cohort.
- Check probability calibration and select a threshold using measured outreach capacity and costs.
- Monitor error rates by customer group and measure intervention outcomes through a controlled pilot.
