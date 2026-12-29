import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression

from api.main import MAX_CHARGE, MAX_TENURE_MONTHS, CustomerFeatures, app
from src.evaluate import select_threshold
from src.predict import ARTIFACT_VERSION, classify, load_model, predict
from src.preprocessing import FEATURES, make_pipeline
from src.schema import CATEGORY_VALUES, INTERNET_ADDONS


def test_model_round_trip(model_file, customer):
    loaded = load_model(model_file)
    x = pd.DataFrame([customer], columns=FEATURES)
    predicted, probabilities = predict(loaded, x)
    assert loaded["threshold"] == 0.4
    assert 0 <= probabilities.item() <= 1
    assert predicted.item() == int(probabilities.item() >= 0.4)


def test_load_rejects_invalid_artifacts(tmp_path):
    path = tmp_path / "invalid.joblib"
    with pytest.raises(FileNotFoundError, match="Model artifact is missing"):
        load_model(path)
    joblib.dump({"version": -1}, path)
    with pytest.raises(ValueError, match="Unsupported"):
        load_model(path)
    joblib.dump({
        "version": ARTIFACT_VERSION,
        "model_name": "Unfitted fixture",
        "pipeline": make_pipeline(LogisticRegression()),
        "threshold": 0.4,
        "features": FEATURES,
    }, path)
    with pytest.raises(ValueError, match="unfitted"):
        load_model(path)


def test_threshold_uses_probability_for_positive_class():
    target = [0, 1, 0, 1]
    probabilities = [0.1, 0.3, 0.4, 0.8]
    assert select_threshold(target, probabilities) == 0.3
    np.testing.assert_array_equal(classify(probabilities, 0.3), [0, 1, 1, 1])


@pytest.fixture
def client(model_file, monkeypatch):
    monkeypatch.setenv("CHURN_MODEL_PATH", str(model_file))
    with TestClient(app) as test_client:
        yield test_client


def test_api_health_and_openapi(client):
    assert set(CustomerFeatures.model_fields) == set(FEATURES)
    assert client.get("/health").json() == {"status": "ok", "model": "Synthetic fixture"}
    assert {"/health", "/predict"} <= set(client.get("/openapi.json").json()["paths"])
    assert client.get("/docs").status_code == 200


def test_api_uses_shared_category_values():
    properties = CustomerFeatures.model_json_schema()["properties"]
    for field, values in CATEGORY_VALUES.items():
        if field == "SeniorCitizen":
            assert properties[field]["minimum"] == min(values)
            assert properties[field]["maximum"] == max(values)
        else:
            assert properties[field]["enum"] == list(values)


@pytest.mark.parametrize("total_charges", [225.0, None])
def test_api_matches_pipeline(client, customer, model_file, total_charges):
    payload = customer | {"TotalCharges": total_charges}
    artifact = load_model(model_file)
    labels, probabilities = predict(artifact, pd.DataFrame([payload], columns=FEATURES))
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert response.json() == {
        "predicted_class": "Yes" if labels[0] else "No",
        "churn_probability": pytest.approx(probabilities[0]),
        "classification_threshold": artifact["threshold"],
    }


@pytest.mark.parametrize(("field", "value"), [
    ("tenure", -1), ("tenure", "3"), ("tenure", 3.0), ("tenure", True),
    ("MonthlyCharges", -1), ("MonthlyCharges", "75.0"), ("MonthlyCharges", False),
    ("TotalCharges", -0.1), ("SeniorCitizen", 2), ("SeniorCitizen", False),
    ("Contract", "Invalid"), ("customerID", "unexpected"),
])
def test_api_rejects_invalid_input(client, customer, field, value):
    response = client.post("/predict", json=customer | {field: value})
    assert response.status_code == 422
    assert any(error["loc"][-1] == field for error in response.json()["detail"])


@pytest.mark.parametrize(("phone", "lines"), [("No", "No"), ("No", "Yes"), ("Yes", "No phone service")])
def test_api_rejects_conflicting_phone_fields(client, customer, phone, lines):
    response = client.post("/predict", json=customer | {"PhoneService": phone, "MultipleLines": lines})
    assert response.status_code == 422
    message = response.json()["detail"][0]["msg"]
    assert "PhoneService" in message and "MultipleLines" in message


@pytest.mark.parametrize("field", INTERNET_ADDONS)
def test_api_rejects_conflicting_internet_addons(client, customer, field):
    for plan, addon, other_addons in [
        ("No", "Yes", "No internet service"),
        ("DSL", "No internet service", "No"),
    ]:
        payload = customer | dict.fromkeys(INTERNET_ADDONS, other_addons) | {
            "InternetService": plan, field: addon,
        }
        response = client.post("/predict", json=payload)
        assert response.status_code == 422
        message = response.json()["detail"][0]["msg"]
        assert field in message and "InternetService" in message


def test_api_accepts_no_service_with_matching_fields(client, customer):
    payload = customer | dict.fromkeys(INTERNET_ADDONS, "No internet service") | {
        "PhoneService": "No", "MultipleLines": "No phone service", "InternetService": "No",
    }
    assert client.post("/predict", json=payload).status_code == 200


@pytest.mark.parametrize(("field", "token"), [
    ("tenure", str(MAX_TENURE_MONTHS + 1)),
    ("tenure", "9" * 400),
    ("tenure", "1e309"),
    ("MonthlyCharges", str(MAX_CHARGE + 1)),
    ("MonthlyCharges", "9" * 400),
    ("MonthlyCharges", "Infinity"),
    ("TotalCharges", "1e308"),
    ("TotalCharges", "1e309"),
    ("TotalCharges", "NaN"),
    ("TotalCharges", "-Infinity"),
])
def test_api_rejects_out_of_scope_numeric_tokens(client, customer, field, token):
    body = json.dumps(customer | {field: "NUMBER_TOKEN"}).replace('"NUMBER_TOKEN"', token)
    response = client.post("/predict", content=body, headers={"Content-Type": "application/json"})
    assert response.status_code == 422
    error = response.json()["detail"][0]
    assert error["loc"] == ["body", field]
    assert "finite" in error["msg"]
    assert "input" not in error


def test_api_rejects_an_integer_beyond_the_json_parser_limit(client, customer):
    body = json.dumps(customer | {"tenure": "NUMBER_TOKEN"}).replace('"NUMBER_TOKEN"', "9" * 5000)
    response = client.post("/predict", content=body, headers={"Content-Type": "application/json"})
    assert response.status_code in (400, 422)
    assert response.json()["detail"]


def test_api_accepts_the_documented_limits_above_the_sample_range(client, customer):
    payload = customer | {
        "tenure": MAX_TENURE_MONTHS, "MonthlyCharges": MAX_CHARGE, "TotalCharges": MAX_CHARGE,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert 0 <= response.json()["churn_probability"] <= 1


def test_api_rejects_incomplete_input(client, customer):
    del customer["TotalCharges"]
    assert client.post("/predict", json=customer).status_code == 422


def test_api_refuses_startup_without_a_model(tmp_path, monkeypatch):
    monkeypatch.setenv("CHURN_MODEL_PATH", str(Path(tmp_path) / "missing.joblib"))
    with pytest.raises(FileNotFoundError, match="Model artifact is missing"):
        with TestClient(app):
            pytest.fail("Startup must fail before the API serves any predictions.")
