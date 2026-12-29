import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.preprocessing import clean_features, development_cv, load_dataset, make_pipeline, model_inputs, split_data


def test_csv_validation_and_row_cleaning(dataset, tmp_path):
    path = tmp_path / "synthetic.csv"
    dataset.loc[1, "TotalCharges"] = " "
    dataset.loc[1, "OnlineBackup"] = " "
    dataset.to_csv(path, index=False)
    frame = load_dataset(path)
    cleaned = clean_features(frame)

    assert frame.shape == (60, 21)
    assert cleaned.loc[0, "TotalCharges"] == 0
    assert np.isnan(cleaned.loc[1, "TotalCharges"])
    assert pd.isna(cleaned.loc[1, "OnlineBackup"])
    assert pd.api.types.is_float_dtype(cleaned["TotalCharges"])


@pytest.mark.parametrize(("field", "value", "error"), [
    ("customerID", "synthetic-001", "unique"),
    ("customerID", "", "present"),
    ("Churn", "Unknown", "Yes and No"),
    ("TotalCharges", "invalid", "parse"),
    ("MonthlyCharges", -10, "non-negative"),
    ("SeniorCitizen", 2, "0 or 1"),
    ("Contract", "Forever", "Contract contains an unsupported category"),
    ("TechSupport", "Always", "TechSupport contains an unsupported category"),
])
def test_invalid_dataset_values(dataset, tmp_path, field, value, error):
    dataset.loc[0, field] = value
    path = tmp_path / "invalid.csv"
    dataset.to_csv(path, index=False)
    with pytest.raises(ValueError, match=error):
        load_dataset(path)


def test_invalid_dataset_schema(dataset, tmp_path):
    path = tmp_path / "invalid.csv"
    dataset.drop(columns="MonthlyCharges").assign(Leak=1).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Missing.*MonthlyCharges.*Extra.*Leak"):
        load_dataset(path)
    with pytest.raises(FileNotFoundError, match="Place the Telco"):
        load_dataset(tmp_path / "absent.csv")


def test_split_is_disjoint_stratified_and_order_independent(dataset):
    dev, test = split_data(dataset)
    dev_shuffled, test_shuffled = split_data(dataset.sample(frac=1, random_state=16))
    assert len(dev) == 48 and len(test) == 12
    assert set(dev["customerID"]).isdisjoint(test["customerID"])
    pd.testing.assert_frame_equal(dev, dev_shuffled)
    pd.testing.assert_frame_equal(test, test_shuffled)
    assert dev["Churn"].eq("Yes").mean() == test["Churn"].eq("Yes").mean()

    x, y = model_inputs(dev)
    assert {"customerID", "Churn"}.isdisjoint(x.columns)
    assert set(y) == {0, 1}
    validation_rows = []
    for training, validation in development_cv().split(x, y):
        assert set(training).isdisjoint(validation)
        assert set(y.iloc[validation]) == {0, 1}
        validation_rows.extend(validation)
    assert sorted(validation_rows) == list(range(len(dev)))


def test_preprocessing_learns_only_from_training_rows(dataset):
    x, y = model_inputs(dataset)
    x_train = x.iloc[:48]
    pipeline = make_pipeline(LogisticRegression(), scale=True).fit(x_train, y.iloc[:48])
    fitted = pipeline.named_steps["preprocess"]
    numbers = fitted.named_transformers_["numeric"]
    assert numbers.named_steps["impute"].statistics_[1] == x_train["MonthlyCharges"].median()
    assert numbers.named_steps["scale"].mean_[1] == x_train["MonthlyCharges"].mean()

    validation = x.iloc[48:].assign(Contract="Unseen contract", MonthlyCharges=np.nan)
    transformed = pipeline[:-1].transform(validation)
    contract_columns = transformed.filter(regex="^Contract_")
    assert contract_columns.shape[1] == 2
    assert contract_columns.eq(0).all().all()
    assert np.isfinite(transformed.to_numpy()).all()
    assert transformed["MonthlyCharges"].eq(0).all()
