"""Replay the recorded development folds to recover the contract error table."""

import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from src.evaluate import assessment, development_contract_errors
from src.preprocessing import DEFAULT_DATA, development_cv, load_dataset, model_inputs, split_data
from src.train import DEFAULT_REPORTS, candidates, compare, configured


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--reports", type=Path, default=DEFAULT_REPORTS)
    args = parser.parse_args()

    reference = json.loads((args.reports / "evaluation.json").read_text(encoding="utf-8"))
    selection = reference["selection"]
    model = selection["model"]
    threshold = selection["threshold"]
    development, _ = split_data(load_dataset(args.data))
    features, target = model_inputs(development)
    folds = list(development_cv().split(features, target))
    pipeline = configured(candidates()[model], selection["parameters"])

    with threadpool_limits(limits=1):
        cv_result, oof = compare(model, selection["variant"], pipeline, features, target, folds)
    replay = assessment(target, oof, threshold)
    recorded = reference["development_oof"]["Final model"]
    np.testing.assert_array_equal(replay["confusion_matrix"], recorded["confusion_matrix"])
    np.testing.assert_allclose(
        [replay["metrics"][metric] for metric in recorded["metrics"]],
        list(recorded["metrics"].values()),
        rtol=0, atol=1e-12,
    )
    np.testing.assert_allclose(
        cv_result["average_precision"], selection["cv_average_precision"], rtol=0, atol=1e-12
    )

    output = args.reports / "development_contract_oof_errors.csv"
    development_contract_errors(features["Contract"], target, oof, threshold).to_csv(output, index=False)
    print(f"Recorded development OOF scores and confusion matrix matched. Wrote {output}.")


if __name__ == "__main__":
    main()
