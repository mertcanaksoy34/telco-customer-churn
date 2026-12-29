"""Compare models on development data, then evaluate the locked result."""

import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from src.evaluate import (
    assessment,
    development_contract_errors,
    error_slices,
    plot_holdout,
    plot_thresholds,
    scores,
    select_threshold,
    threshold_analysis,
    write_json,
)
from src.predict import ARTIFACT_VERSION, DEFAULT_MODEL, churn_probabilities, classify, save_model
from src.preprocessing import (
    DEFAULT_DATA,
    FEATURES,
    N_FOLDS,
    SEED,
    TEST_SIZE,
    development_cv,
    load_dataset,
    make_pipeline,
    model_inputs,
    split_data,
)

DEFAULT_REPORTS = Path("reports")
DUMMY = "Dummy (most frequent)"
LOGISTIC = "Logistic Regression"
N_TRIALS = 12
N_TUNED = 2


def candidates():
    return {
        DUMMY: make_pipeline(DummyClassifier(strategy="most_frequent")),
        LOGISTIC: make_pipeline(LogisticRegression(max_iter=1000, random_state=SEED), scale=True),
        "Random Forest": make_pipeline(RandomForestClassifier(
            n_estimators=200, random_state=SEED, n_jobs=1
        )),
        "Gradient Boosting": make_pipeline(GradientBoostingClassifier(random_state=SEED)),
        "XGBoost": make_pipeline(XGBClassifier(
            n_estimators=150, max_depth=4, learning_rate=0.05, tree_method="hist",
            random_state=SEED, n_jobs=1, eval_metric="logloss",
        )),
        "LightGBM": make_pipeline(LGBMClassifier(
            n_estimators=150, learning_rate=0.05, random_state=SEED, n_jobs=1,
            verbosity=-1, deterministic=True, force_col_wise=True,
        )),
        "CatBoost": make_pipeline(CatBoostClassifier(
            iterations=200, depth=5, learning_rate=0.05, random_seed=SEED,
            thread_count=1, verbose=False, allow_writing_files=False,
        )),
    }


def search_parameters(name, trial):
    if name == LOGISTIC:
        return {
            "C": trial.suggest_float("C", 0.01, 10.0, log=True),
            "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        }
    if name == "Random Forest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 300, step=50),
            "max_depth": trial.suggest_int("max_depth", 4, 16),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 2, 24),
            "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        }
    learning_rate = trial.suggest_float("learning_rate", 0.015, 0.15, log=True)
    if name == "CatBoost":
        return {
            "learning_rate": learning_rate,
            "iterations": trial.suggest_int("iterations", 75, 300, step=25),
            "depth": trial.suggest_int("depth", 3, 7),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 30.0, log=True),
        }
    search = {
        "learning_rate": learning_rate,
        "n_estimators": trial.suggest_int("n_estimators", 75, 300, step=25),
    }
    if name == "LightGBM":
        return search | {
            "num_leaves": trial.suggest_int("num_leaves", 6, 40),
            "min_child_samples": trial.suggest_int("min_child_samples", 15, 90),
        }
    if name == "XGBoost":
        return search | {
            "max_depth": trial.suggest_int("max_depth", 2, 6),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 16),
            "reg_lambda": trial.suggest_float("reg_lambda", 1.0, 25.0, log=True),
        }
    if name == "Gradient Boosting":
        return search | {
            "max_depth": trial.suggest_int("max_depth", 1, 4),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 50),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
        }
    raise ValueError(f"No Optuna search space for {name}.")


def configured(pipeline, parameters):
    return clone(pipeline).set_params(**{
        f"classifier__{key}": value for key, value in parameters.items()
    })


def compare(name, variant, pipeline, x, y, folds):
    predictions = np.empty(len(y))
    fold_results = []
    for training, validation in folds:
        started = perf_counter()
        fitted = clone(pipeline).fit(x.iloc[training], y.iloc[training])
        fit_seconds = perf_counter() - started
        validation_x = x.iloc[validation]
        started = perf_counter()
        probabilities = churn_probabilities(fitted, validation_x)
        predict_seconds = perf_counter() - started
        predictions[validation] = probabilities
        fold_results.append(scores(y.iloc[validation], probabilities) | {
            "fit_seconds": fit_seconds,
            "predict_ms_per_1000": 1_000_000 * predict_seconds / len(validation),
        })
    table = pd.DataFrame(fold_results)
    result = {"model": name, "variant": variant} | table.mean().to_dict()
    result["average_precision_std"] = table["average_precision"].std(ddof=1)
    print(f"{name} ({variant}): CV average precision {result['average_precision']:.4f}", flush=True)
    return result, predictions


def optimize(name, pipeline, x, y, folds, n_trials):
    def objective(trial):
        parameters = search_parameters(name, trial)
        fold_ap = cross_val_score(
            configured(pipeline, parameters), x, y, cv=folds,
            scoring="average_precision", error_score="raise", n_jobs=1,
        )
        trial.set_user_attr("fold_average_precision", fold_ap.tolist())
        return fold_ap.mean()

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED)
    )
    study.optimize(objective, n_trials=n_trials)
    trials = []
    for trial in study.trials:
        trials.append({
            "model": name,
            "trial": trial.number,
            "state": trial.state.name,
            "average_precision": trial.value,
            "seconds": trial.duration.total_seconds(),
            "parameters": json.dumps(trial.params, sort_keys=True),
            "fold_average_precision": json.dumps(trial.user_attrs.get("fold_average_precision")),
        })
    return configured(pipeline, study.best_params), study.best_params, trials


def develop(x, y, n_trials):
    """Select the pipeline and threshold using development data exclusively."""
    folds = list(development_cv().split(x, y))
    ranked = []
    baselines = {}
    trials = []
    for name, pipeline in candidates().items():
        result, oof = compare(name, "default", pipeline, x, y, folds)
        ranked.append((result, pipeline, oof, {}))
        if name in (DUMMY, LOGISTIC):
            baselines[name] = oof

    eligible = (entry for entry in ranked if entry[0]["model"] != DUMMY)
    promising = sorted(eligible, key=lambda entry: -entry[0]["average_precision"])[:N_TUNED]
    for result, pipeline, _, _ in promising:
        name = result["model"]
        print(f"Running {n_trials} Optuna trials for {name}", flush=True)
        tuned, parameters, log = optimize(name, pipeline, x, y, folds, n_trials)
        tuned_result, oof = compare(name, "tuned", tuned, x, y, folds)
        ranked.append((tuned_result, tuned, oof, parameters))
        trials.extend(log)

    ranked.sort(key=lambda entry: -entry[0]["average_precision"])
    winner, pipeline, oof, parameters = next(
        entry for entry in ranked if entry[0]["model"] != DUMMY
    )
    threshold = select_threshold(y, oof)
    return {
        "comparison": pd.DataFrame([entry[0] for entry in ranked]),
        "trials": pd.DataFrame(trials),
        "winner": winner,
        "parameters": parameters,
        "pipeline": pipeline,
        "threshold": threshold,
        "oof": oof,
        "baselines": baselines,
    }


def train(data_path, model_path, reports_path, n_trials):
    if n_trials < 1:
        raise ValueError("At least one Optuna trial per selected model is required.")
    development, holdout = split_data(load_dataset(data_path))
    x_dev, y_dev = model_inputs(development)
    experiment = develop(x_dev, y_dev, n_trials)
    threshold = experiment["threshold"]
    final_model = experiment["pipeline"].fit(x_dev, y_dev)
    baseline_models = {
        name: pipeline.fit(x_dev, y_dev)
        for name, pipeline in candidates().items()
        if name in (DUMMY, LOGISTIC)
    }

    # The holdout is first scored after all selection and fitting are complete.
    x_test, y_test = model_inputs(holdout)
    probabilities = {
        name: churn_probabilities(pipeline, x_test)
        for name, pipeline in (baseline_models | {"Final model": final_model}).items()
    }
    holdout_results = {
        name: assessment(y_test, values, threshold if name == "Final model" else 0.5)
        for name, values in probabilities.items()
    }
    holdout_results["Final model at 0.5"] = assessment(y_test, probabilities["Final model"], 0.5)
    results = {
        "split": {
            "seed": SEED,
            "holdout_fraction": TEST_SIZE,
            "cv_folds": N_FOLDS,
            "development_customers": len(y_dev),
            "development_churn": int(y_dev.sum()),
            "holdout_customers": len(y_test),
            "holdout_churn": int(y_test.sum()),
        },
        "selection": {
            "model": experiment["winner"]["model"],
            "variant": experiment["winner"]["variant"],
            "parameters": experiment["parameters"],
            "trials_per_model": n_trials,
            "cv_average_precision": experiment["winner"]["average_precision"],
            "threshold_rule": "Maximum development out-of-fold F1 (highest cutoff on ties)",
            "threshold": threshold,
        },
        "development_oof": {
            name: assessment(y_dev, values, 0.5)
            for name, values in experiment["baselines"].items()
        } | {"Final model": assessment(y_dev, experiment["oof"], threshold)},
        "holdout": holdout_results,
        "environment": {
            "python": platform.python_version(),
            **{package: version(package) for package in (
                "numpy", "pandas", "scikit-learn", "xgboost-cpu", "lightgbm", "catboost", "optuna"
            )},
        },
    }
    artifact = {
        "version": ARTIFACT_VERSION,
        "pipeline": final_model,
        "features": FEATURES,
        "model_name": experiment["winner"]["model"],
        "threshold": threshold,
    }

    reports_path.mkdir(parents=True, exist_ok=True)
    experiment["comparison"].to_csv(reports_path / "model_comparison.csv", index=False)
    experiment["trials"].to_csv(reports_path / "optuna_trials.csv", index=False)
    thresholds = threshold_analysis(y_dev, experiment["oof"], threshold)
    thresholds.to_csv(reports_path / "threshold_analysis.csv", index=False)
    plot_thresholds(thresholds, reports_path / "threshold_analysis.png")
    development_contract_errors(x_dev["Contract"], y_dev, experiment["oof"], threshold).to_csv(
        reports_path / "development_contract_oof_errors.csv", index=False
    )
    predictions = classify(probabilities["Final model"], threshold)
    error_slices(x_test, y_test, predictions).to_csv(reports_path / "holdout_errors.csv", index=False)
    plot_holdout(y_test, probabilities, holdout_results, reports_path)
    write_json(reports_path / "evaluation.json", results)
    save_model(artifact, model_path)
    print(f"Selected {artifact['model_name']} at threshold {threshold:.4f}.")
    print(f"Model: {model_path} | Reports: {reports_path}")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--reports", type=Path, default=DEFAULT_REPORTS)
    parser.add_argument("--trials", type=int, default=N_TRIALS, help="Optuna trials per selected model")
    args = parser.parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    with threadpool_limits(limits=1):
        train(args.data, args.model, args.reports, args.trials)


if __name__ == "__main__":
    main()
