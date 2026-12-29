"""Small synthetic fixtures for offline tests only."""

import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.predict import ARTIFACT_VERSION, save_model
from src.preprocessing import FEATURES, make_pipeline, model_inputs


@pytest.fixture
def customer():
    return {
        "tenure": 3,
        "MonthlyCharges": 75.0,
        "TotalCharges": 225.0,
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
        "PaymentMethod": "Electronic check",
    }


@pytest.fixture
def dataset(customer):
    rows = []
    for i in range(60):
        churn = i % 3 == 0
        rows.append(customer | {
            "customerID": f"synthetic-{i:03}",
            "Churn": "Yes" if churn else "No",
            "tenure": i,
            "MonthlyCharges": float(50 + i),
            "TotalCharges": " " if i == 0 else str(i * (50 + i)),
            "Contract": "Month-to-month" if churn else "Two year",
        })
    return pd.DataFrame(rows)


@pytest.fixture
def model_file(dataset, tmp_path):
    x, y = model_inputs(dataset)
    pipeline = make_pipeline(LogisticRegression(), scale=True).fit(x, y)
    path = tmp_path / "synthetic.joblib"
    save_model({
        "version": ARTIFACT_VERSION,
        "model_name": "Synthetic fixture",
        "features": FEATURES,
        "threshold": 0.4,
        "pipeline": pipeline,
    }, path)
    return path
