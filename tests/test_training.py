import optuna
import pandas as pd
import pytest

from src.evaluate import development_contract_errors
from src.train import LOGISTIC, candidates, configured, search_parameters


def test_development_contract_errors_uses_segment_denominators():
    contracts = pd.Series(["Month-to-month", "Month-to-month", "One year", "Two year", "Two year"])
    target = pd.Series([1, 0, 1, 0, 0])
    segments = development_contract_errors(contracts, target, [0.9, 0.8, 0.1, 0.4, 0.1], 0.4)
    month, year, two = (segments.set_index("contract").loc[name] for name in contracts.unique())
    assert month["customer_count"] == 2
    assert month["actual_positive_count"] == 1
    assert month["precision"] == 0.5 and month["recall"] == 1
    assert month["false_positives"] == 1 and month["false_negatives"] == 0
    assert pd.isna(year["precision"]) and year["recall"] == 0
    assert year["predicted_positive_count"] == 0 and year["false_negatives"] == 1
    assert two["precision"] == 0 and pd.isna(two["recall"])


@pytest.mark.parametrize("name", [
    LOGISTIC, "Random Forest", "Gradient Boosting", "XGBoost", "LightGBM", "CatBoost",
])
def test_optuna_parameters_recreate_the_evaluated_pipeline(name):
    trial = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=42)).ask()
    parameters = search_parameters(name, trial)
    assert parameters == trial.params
    restored = configured(candidates()[name], trial.params).named_steps["classifier"]
    actual = restored.get_params()
    assert {parameter: actual[parameter] for parameter in parameters} == parameters
