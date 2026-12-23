from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score,
    precision_score, recall_score, ConfusionMatrixDisplay, RocCurveDisplay,
    PrecisionRecallDisplay, roc_auc_score, average_precision_score,
)
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline

from bugfix_agent.ml.features import NUMERIC_FEATURES, build_feature_frame

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATASET = PROJECT_ROOT / "data" / "demo_bug_training.csv"
DEFAULT_MODEL = PROJECT_ROOT / "models" / "bug_classifier.joblib"
DEFAULT_METRICS = PROJECT_ROOT / "models" / "training_metrics.json"
DEFAULT_OUTPUTS = PROJECT_ROOT / "outputs"


@dataclass
class TrainingSummary:
    rows: int
    train_rows: int
    validation_rows: int
    test_rows: int
    train_class_distribution: dict[str, int]
    validation_class_distribution: dict[str, int]
    test_class_distribution: dict[str, int]
    validation_accuracy: float
    validation_precision: float
    validation_recall: float
    validation_f1: float
    accuracy: float
    precision: float
    recall: float
    f1: float
    confusion_matrix: list[list[int]]
    classification_report: dict[str, Any]
    note: str


def build_pipeline(random_state: int = 42) -> Pipeline:
    feature_transformer = ColumnTransformer(
        transformers=[
            ("text", TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=1, sublinear_tf=True), "text_context"),
            ("numeric", "passthrough", NUMERIC_FEATURES),
            ("language", OneHotEncoder(handle_unknown="ignore"), ["language"]),
        ],
        remainder="drop",
    )
    classifier = RandomForestClassifier(
        n_estimators=250, max_features="sqrt", class_weight="balanced",
        random_state=random_state, n_jobs=-1, min_samples_leaf=1,
    )
    return Pipeline([("features", feature_transformer), ("classifier", classifier)])


def _scores(y_true, predictions, probabilities) -> dict[str, Any]:
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "average_precision": float(average_precision_score(y_true, probabilities)),
        "confusion_matrix": confusion_matrix(y_true, predictions, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            y_true, predictions, labels=[0, 1],
            target_names=["safe", "vulnerable"], output_dict=True, zero_division=0,
        ),
    }


def _save_evaluation_artifacts(output_dir: Path, y_test, baseline_pred, baseline_prob,
                               tuned_pred, tuned_prob, languages, comparison):
    output_dir.mkdir(parents=True, exist_ok=True)

    # Side-by-side confusion matrices.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, pred, title in [
        (axes[0], baseline_pred, "Baseline Random Forest"),
        (axes[1], tuned_pred, "Tuned Random Forest"),
    ]:
        ConfusionMatrixDisplay(
            confusion_matrix(y_test, pred, labels=[0, 1]),
            display_labels=["Safe (0)", "Vulnerable (1)"],
        ).plot(ax=ax, colorbar=False, values_format="d")
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrices.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    RocCurveDisplay.from_predictions(y_test, baseline_prob, name="Baseline RF", ax=ax)
    RocCurveDisplay.from_predictions(y_test, tuned_prob, name="Tuned RF", ax=ax)
    ax.set_title("ROC curves – held-out test set")
    fig.tight_layout()
    fig.savefig(output_dir / "roc_curves.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    PrecisionRecallDisplay.from_predictions(y_test, baseline_prob, name="Baseline RF", ax=ax)
    PrecisionRecallDisplay.from_predictions(y_test, tuned_prob, name="Tuned RF", ax=ax)
    ax.set_title("Precision–Recall curves – held-out test set")
    fig.tight_layout()
    fig.savefig(output_dir / "precision_recall_curves.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    rows = []
    for language in sorted(pd.Series(languages).astype(str).unique()):
        mask = np.asarray(pd.Series(languages).astype(str) == language)
        if int(mask.sum()) == 0:
            continue
        rows.append({
            "language": language,
            "test_rows": int(mask.sum()),
            "accuracy": float(accuracy_score(y_test[mask], tuned_pred[mask])),
            "precision_vulnerable": float(precision_score(y_test[mask], tuned_pred[mask], zero_division=0)),
            "recall_vulnerable": float(recall_score(y_test[mask], tuned_pred[mask], zero_division=0)),
            "f1_vulnerable": float(f1_score(y_test[mask], tuned_pred[mask], zero_division=0)),
        })
    pd.DataFrame(rows).to_csv(output_dir / "language_wise_metrics.csv", index=False)
    pd.DataFrame(comparison).to_csv(output_dir / "model_comparison.csv", index=False)


def train_and_evaluate(
    dataset_path: str | Path = DEFAULT_DATASET,
    model_path: str | Path = DEFAULT_MODEL,
    metrics_path: str | Path = DEFAULT_METRICS,
    random_state: int = 42,
    tune: bool = True,
    n_iter: int = 12,
    cv_folds: int = 3,
) -> TrainingSummary:
    """Fit baseline and optionally tune one Random Forest; never tune on the test set."""
    dataset_path, model_path, metrics_path = map(Path, (dataset_path, model_path, metrics_path))
    if not dataset_path.exists():
        raise FileNotFoundError(f"Training dataset not found: {dataset_path}")
    data = pd.read_csv(dataset_path)
    required = {"source_code", "label"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Training CSV is missing required columns: {', '.join(sorted(missing))}")
    data = data.dropna(subset=["source_code", "label"]).copy()
    data["label"] = pd.to_numeric(data["label"], errors="coerce")
    data = data.dropna(subset=["label"])
    data["label"] = data["label"].astype(int)
    if set(data["label"].unique()) != {0, 1}:
        raise ValueError("Labels must contain both classes: 0=safe, 1=vulnerable.")
    if min(data["label"].value_counts()) < max(4, cv_folds):
        raise ValueError("Not enough examples in each class for the requested stratified split/CV.")
    if "language" not in data.columns:
        data["language"] = "python"
    data["language"] = data["language"].fillna("unknown").astype(str).str.lower()

    X = build_feature_frame(data.to_dict(orient="records"))
    y = data["label"].to_numpy()
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=random_state, stratify=y
    )
    X_valid, X_test, y_valid, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=random_state, stratify=y_temp
    )

    baseline = build_pipeline(random_state)
    baseline.fit(X_train, y_train)
    baseline_valid_pred = baseline.predict(X_valid)
    baseline_valid_prob = baseline.predict_proba(X_valid)[:, 1]
    baseline_test_pred = baseline.predict(X_test)
    baseline_test_prob = baseline.predict_proba(X_test)[:, 1]
    baseline_test = _scores(y_test, baseline_test_pred, baseline_test_prob)

    selected = baseline
    best_params: dict[str, Any] = {}
    cv_best_f1 = None
    if tune:
        # Search is deliberately limited to Random Forest hyperparameters only.
        parameter_space = {
            "classifier__n_estimators": [150, 250, 350, 450],
            "classifier__max_depth": [None, 25, 40, 60],
            "classifier__min_samples_split": [2, 5, 10],
            "classifier__min_samples_leaf": [1, 2, 4],
            "classifier__max_features": ["sqrt", 0.3, 0.5],
            "classifier__class_weight": ["balanced", "balanced_subsample", None],
        }
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
        search = RandomizedSearchCV(
            estimator=build_pipeline(random_state),
            param_distributions=parameter_space,
            n_iter=max(1, n_iter),
            scoring="f1",
            n_jobs=1,
            cv=cv,
            random_state=random_state,
            verbose=1,
            refit=True,
            return_train_score=False,
        )
        search.fit(X_train, y_train)
        selected = search.best_estimator_
        best_params = search.best_params_
        cv_best_f1 = float(search.best_score_)

    tuned_valid_pred = selected.predict(X_valid)
    tuned_valid_prob = selected.predict_proba(X_valid)[:, 1]
    tuned_test_pred = selected.predict(X_test)
    tuned_test_prob = selected.predict_proba(X_test)[:, 1]
    tuned_test = _scores(y_test, tuned_test_pred, tuned_test_prob)

    comparison = [
        {"model": "Baseline Random Forest", **baseline_test},
        {"model": "Tuned Random Forest", **tuned_test},
    ]
    output_dir = DEFAULT_OUTPUTS
    _save_evaluation_artifacts(
        output_dir, y_test, baseline_test_pred, baseline_test_prob,
        tuned_test_pred, tuned_test_prob, X_test["language"].to_numpy(), comparison,
    )

    summary = TrainingSummary(
        rows=len(data),
        train_rows=len(X_train),
        validation_rows=len(X_valid),
        test_rows=len(X_test),
        train_class_distribution={str(int(k)): int(v) for k, v in pd.Series(y_train).value_counts().sort_index().items()},
        validation_class_distribution={str(int(k)): int(v) for k, v in pd.Series(y_valid).value_counts().sort_index().items()},
        test_class_distribution={str(int(k)): int(v) for k, v in pd.Series(y_test).value_counts().sort_index().items()},
        validation_accuracy=float(accuracy_score(y_valid, tuned_valid_pred)),
        validation_precision=float(precision_score(y_valid, tuned_valid_pred, zero_division=0)),
        validation_recall=float(recall_score(y_valid, tuned_valid_pred, zero_division=0)),
        validation_f1=float(f1_score(y_valid, tuned_valid_pred, zero_division=0)),
        accuracy=tuned_test["accuracy"],
        precision=tuned_test["precision"],
        recall=tuned_test["recall"],
        f1=tuned_test["f1"],
        confusion_matrix=tuned_test["confusion_matrix"],
        classification_report=tuned_test["classification_report"],
        note=("Labels: 0=safe/non-vulnerable, 1=vulnerable. The test set is held out from hyperparameter "
              "selection. Scores describe this dataset and split; they do not guarantee detection of all "
              "software vulnerabilities or general logical bugs."),
    )
    report = asdict(summary)
    report.update({
        "label_mapping": {"0": "safe/non-vulnerable", "1": "vulnerable"},
        "baseline_test_metrics": baseline_test,
        "tuned_test_metrics": tuned_test,
        "baseline_validation_metrics": _scores(y_valid, baseline_valid_pred, baseline_valid_prob),
        "tuned_validation_metrics": _scores(y_valid, tuned_valid_pred, tuned_valid_prob),
        "tuning": {
            "enabled": bool(tune), "method": "RandomizedSearchCV",
            "scoring": "f1 for vulnerable class", "cv_folds": cv_folds if tune else 0,
            "n_iter": n_iter if tune else 0, "best_cv_f1": cv_best_f1,
            "best_parameters": best_params,
        },
        "artifacts": [
            "outputs/confusion_matrices.png", "outputs/roc_curves.png",
            "outputs/precision_recall_curves.png", "outputs/language_wise_metrics.csv",
            "outputs/model_comparison.csv",
        ],
    })
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(selected, model_path)
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    (model_path.parent / "best_parameters.json").write_text(
        json.dumps(best_params, indent=2), encoding="utf-8"
    )
    return summary


def load_model(model_path: str | Path = DEFAULT_MODEL) -> Pipeline:
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model artefact not found at {path}. Train it with scripts/train_model.py.")
    return joblib.load(path)
