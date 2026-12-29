"""Validate the dataset and share the same feature preparation across models."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.schema import CATEGORY_VALUES

SEED = 42
TEST_SIZE = 0.20
N_FOLDS = 5
DEFAULT_DATA = Path("data/telco_customer_churn.csv")
ID = "customerID"
TARGET = "Churn"
TARGET_CODES = {"No": 0, "Yes": 1}
NUMERIC = ("tenure", "MonthlyCharges", "TotalCharges")
CATEGORICAL = tuple(CATEGORY_VALUES)
FEATURES = (*NUMERIC, *CATEGORICAL)


def clean_features(frame):
    """Apply row-level rules that do not learn from other customers."""
    features = frame.loc[:, list(FEATURES)].copy()
    for column in NUMERIC:
        values = features[column].replace(r"^\s*$", np.nan, regex=True)
        features[column] = pd.to_numeric(values).astype(float)

    values = features[list(NUMERIC)]
    if np.isinf(values).any().any() or values.lt(0).any().any():
        raise ValueError("Tenure and charge values must be finite and non-negative.")
    if features["tenure"].dropna().mod(1).ne(0).any():
        raise ValueError("Tenure must be a whole number of months.")

    zero_total = features["tenure"].eq(0) & features["TotalCharges"].isna()
    features.loc[zero_total, "TotalCharges"] = 0.0
    for column in CATEGORICAL:
        values = features[column].replace(r"^\s*$", np.nan, regex=True)
        features[column] = values.astype(object).where(values.notna(), np.nan)
    if not features["SeniorCitizen"].dropna().isin(CATEGORY_VALUES["SeniorCitizen"]).all():
        raise ValueError("SeniorCitizen must be 0 or 1.")
    return features


def load_dataset(path=DEFAULT_DATA):
    """Read and validate the raw CSV while keeping it available for EDA."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Place the Telco Customer Churn CSV at {path}.")
    frame = pd.read_csv(path, dtype={ID: "string", "TotalCharges": "object"})
    expected = {ID, TARGET, *FEATURES}
    missing = expected - set(frame.columns)
    extra = set(frame.columns) - expected
    if missing or extra:
        raise ValueError(f"Invalid dataset columns. Missing: {sorted(missing)}. Extra: {sorted(extra)}.")

    frame[ID] = frame[ID].str.strip()
    if frame[ID].isna().any() or frame[ID].eq("").any() or frame[ID].duplicated().any():
        raise ValueError("Customer IDs must be present and unique.")
    if set(frame[TARGET].dropna().unique()) != set(TARGET_CODES) or frame[TARGET].isna().any():
        raise ValueError("Churn must contain both Yes and No and cannot be missing.")
    cleaned = clean_features(frame)
    for column, allowed_values in CATEGORY_VALUES.items():
        if not cleaned[column].dropna().isin(allowed_values).all():
            raise ValueError(f"{column} contains an unsupported category. Expected {allowed_values}.")
    return frame


def split_data(frame):
    """Sort by customer ID so equivalent CSV row orders give the same holdout."""
    ordered = frame.sort_values(ID).reset_index(drop=True)
    return train_test_split(
        ordered, test_size=TEST_SIZE, random_state=SEED, stratify=ordered[TARGET]
    )


def model_inputs(frame):
    return frame.loc[:, list(FEATURES)], frame[TARGET].map(TARGET_CODES).astype(int)


def development_cv():
    return StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)


def make_pipeline(estimator, *, scale=False):
    numeric_steps = [("impute", SimpleImputer(strategy="median", keep_empty_features=True))]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))
    categorical_steps = [
        ("impute", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]
    preprocess = ColumnTransformer([
        ("numeric", Pipeline(numeric_steps), list(NUMERIC)),
        ("categorical", Pipeline(categorical_steps), list(CATEGORICAL)),
    ], verbose_feature_names_out=False).set_output(transform="pandas")
    return Pipeline([
        ("clean", FunctionTransformer(clean_features, feature_names_out="one-to-one")),
        ("preprocess", preprocess),
        ("classifier", estimator),
    ])
