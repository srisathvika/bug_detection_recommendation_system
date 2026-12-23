from __future__ import annotations

from typing import Any, Mapping

import pandas as pd

from bugfix_agent.ml.features import build_feature_frame


class BugDetectionAgent:
    """Runs the trained Random Forest pipeline and reports calibrated-as-modelled scores.

    The returned probability is the estimator's class probability. It is not guaranteed
    to be statistically calibrated and must not be interpreted as certainty.
    """

    def __init__(self, model: Any):
        self.model = model

    def analyse(self, record: Mapping[str, Any]) -> dict[str, Any]:
        features = build_feature_frame([record])
        prediction = int(self.model.predict(features)[0])
        probabilities = self.model.predict_proba(features)[0]
        classes = list(self.model.named_steps["classifier"].classes_)
        probability_by_class = {int(label): float(prob) for label, prob in zip(classes, probabilities)}
        bug_probability = probability_by_class.get(1, 0.0)
        confidence = max(probability_by_class.values()) if probability_by_class else 0.0
        return {
            "predicted_label": prediction,
            "predicted_category": "Potential vulnerability" if prediction == 1 else "No vulnerability predicted",
            "bug_probability": bug_probability,
            "vulnerability_probability": bug_probability,
            "prediction_confidence": confidence,
            "probabilities": {
                "non_defective": probability_by_class.get(0, 0.0),
                "defective": probability_by_class.get(1, 0.0),
            },
            "model_notice": "Prediction is a prioritisation aid. Review security evidence and tests before acting.",
        }
