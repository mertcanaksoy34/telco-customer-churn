"""Calculate scores and write aggregate evaluation outputs."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.predict import classify


def scores(target, probabilities, threshold=0.5):
    predictions = classify(probabilities, threshold)
    return {
        "accuracy": accuracy_score(target, predictions),
        "precision": precision_score(target, predictions, zero_division=0),
        "recall": recall_score(target, predictions, zero_division=0),
        "f1": f1_score(target, predictions, zero_division=0),
        "roc_auc": roc_auc_score(target, probabilities),
        "average_precision": average_precision_score(target, probabilities),
    }


def select_threshold(target, probabilities):
    """Maximize F1 over attainable cutoffs, preferring the higher cutoff on ties."""
    precision, recall, thresholds = precision_recall_curve(target, probabilities)
    numerator = 2 * precision[:-1] * recall[:-1]
    denominator = precision[:-1] + recall[:-1]
    f1 = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator != 0)
    best_index = len(f1) - 1 - np.argmax(f1[::-1])
    return float(thresholds[best_index])


def threshold_analysis(target, probabilities, selected):
    rows = []
    for threshold in sorted({*np.linspace(0, 1, 101), selected}):
        predicted = classify(probabilities, threshold)
        rows.append({
            "threshold": threshold,
            "selected": threshold == selected,
            "precision": precision_score(target, predicted, zero_division=0),
            "recall": recall_score(target, predicted, zero_division=0),
            "f1": f1_score(target, predicted, zero_division=0),
            "flagged_fraction": predicted.mean(),
        })
    return pd.DataFrame(rows)


def error_slices(features, target, predictions):
    errors = pd.DataFrame({
        "actual_churn": target,
        "false_positive": (target == 0) & (predictions == 1),
        "false_negative": (target == 1) & (predictions == 0),
    })
    groups = {
        "Contract": features["Contract"],
        "Tenure": pd.cut(features["tenure"], [-1, 6, 24, np.inf], labels=["0-6", "7-24", "25+"]),
        "SeniorCitizen": features["SeniorCitizen"].map({0: "No", 1: "Yes"}),
    }
    tables = []
    for name, group in groups.items():
        table = errors.groupby(group, observed=True, dropna=False).agg(
            customers=("actual_churn", "size"),
            actual_churn=("actual_churn", "sum"),
            false_positive=("false_positive", "sum"),
            false_negative=("false_negative", "sum"),
        ).rename_axis("group").reset_index()
        table.insert(0, "feature", name)
        table["false_positive_rate"] = table["false_positive"] / (table["customers"] - table["actual_churn"])
        table["false_negative_rate"] = table["false_negative"] / table["actual_churn"]
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def development_contract_errors(contracts, target, probabilities, threshold):
    """Summarize development OOF decisions at the existing global cutoff."""
    predicted = classify(probabilities, threshold)
    decisions = pd.DataFrame({
        "contract": contracts,
        "actual_positive": target,
        "predicted_positive": predicted,
        "true_positive": (target == 1) & (predicted == 1),
    })
    counts = decisions.groupby("contract", dropna=False, observed=True).agg(
        customer_count=("actual_positive", "size"),
        actual_positive_count=("actual_positive", "sum"),
        predicted_positive_count=("predicted_positive", "sum"),
        true_positives=("true_positive", "sum"),
    )
    counts["precision"] = counts["true_positives"] / counts["predicted_positive_count"]
    counts["recall"] = counts["true_positives"] / counts["actual_positive_count"]
    counts["false_positives"] = counts["predicted_positive_count"] - counts["true_positives"]
    counts["false_negatives"] = counts["actual_positive_count"] - counts["true_positives"]
    return counts.reset_index()


def assessment(target, probabilities, threshold):
    predictions = classify(probabilities, threshold)
    return {
        "threshold": threshold,
        "metrics": scores(target, probabilities, threshold),
        "confusion_matrix": confusion_matrix(target, predictions, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            target, predictions, labels=[0, 1], target_names=["No churn", "Churn"],
            output_dict=True, zero_division=0,
        ),
    }


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def plot_thresholds(table, output):
    fig, ax = plt.subplots(figsize=(8, 5))
    table.plot(x="threshold", y=["precision", "recall", "f1", "flagged_fraction"], ax=ax)
    ax.axvline(table.loc[table["selected"], "threshold"].item(), color="black", linestyle="--")
    ax.set(title="Development Out-of-Fold Threshold Analysis", xlabel="Churn Threshold", ylabel="Score")
    fig.savefig(output, dpi=125, bbox_inches="tight")
    plt.close(fig)


def plot_holdout(target, probabilities, results, directory):
    for display, title, filename in [
        (RocCurveDisplay, "Holdout ROC Curve", "roc_curve.png"),
        (PrecisionRecallDisplay, "Holdout Precision-Recall Curve", "precision_recall_curve.png"),
    ]:
        fig, ax = plt.subplots(figsize=(7, 5))
        for name in ("Logistic Regression", "Final model"):
            display.from_predictions(target, probabilities[name], name=name, ax=ax)
        if display is PrecisionRecallDisplay:
            ax.axhline(target.mean(), linestyle="--", color="gray", label="Churn prevalence")
        else:
            ax.plot([0, 1], [0, 1], "--", color="gray", label="Chance")
        ax.set_title(title)
        ax.legend()
        fig.savefig(directory / filename, dpi=125, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for name, ax in zip(("Logistic Regression", "Final model"), axes):
        matrix = np.asarray(results[name]["confusion_matrix"])
        ConfusionMatrixDisplay(matrix, display_labels=["No churn", "Churn"]).plot(
            cmap="Blues", ax=ax, colorbar=False
        )
        ax.set_title(f"{name}\nThreshold {results[name]['threshold']:.3f}")
    fig.savefig(directory / "confusion_matrix.png", dpi=125, bbox_inches="tight")
    plt.close(fig)
