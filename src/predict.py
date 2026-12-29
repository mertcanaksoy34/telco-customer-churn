"""Save, load and use the fitted preprocessing and classifier together."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from src.preprocessing import FEATURES

DEFAULT_MODEL = Path("models/churn.joblib")
ARTIFACT_VERSION = 1


def save_model(artifact, path=DEFAULT_MODEL):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".joblib", delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        joblib.dump(artifact, temporary_path, compress=3)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def load_model(path=DEFAULT_MODEL):
    """Load a trusted local joblib artifact produced by training."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Model artifact is missing at {path}. Run python -m src.train.")
    artifact = joblib.load(path)
    if not isinstance(artifact, dict) or artifact.get("version") != ARTIFACT_VERSION:
        raise ValueError("Unsupported model artifact version.")
    pipeline = artifact.get("pipeline")
    threshold = artifact.get("threshold")
    model_name = artifact.get("model_name")
    if (
        not isinstance(pipeline, Pipeline)
        or tuple(pipeline.named_steps) != ("clean", "preprocess", "classifier")
        or artifact.get("features") != FEATURES
        or not isinstance(model_name, str)
        or not model_name.strip()
        or not isinstance(threshold, (int, float))
        or not 0 <= threshold <= 1
    ):
        raise ValueError("Invalid model pipeline, features, name, or decision threshold.")
    try:
        check_is_fitted(pipeline.named_steps["preprocess"])
        check_is_fitted(pipeline.named_steps["classifier"])
    except NotFittedError as exc:
        raise ValueError("Model artifact contains an unfitted pipeline.") from exc
    if not callable(getattr(pipeline, "predict_proba", None)) or not np.array_equal(pipeline.classes_, [0, 1]):
        raise ValueError("Model artifact must predict probabilities for classes 0 and 1.")
    return artifact


def churn_probabilities(pipeline, features):
    return pipeline.predict_proba(features)[:, 1]


def classify(probabilities, threshold):
    return (np.asarray(probabilities) >= threshold).astype(int)


def predict(artifact, features):
    probabilities = churn_probabilities(artifact["pipeline"], features)
    return classify(probabilities, artifact["threshold"]), probabilities
