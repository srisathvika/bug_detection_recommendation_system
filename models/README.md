The demo classifier is included as `bug_classifier.joblib`, with its held-out evaluation summary in `training_metrics.json`.

The bundled model was trained from the small synthetic demonstration dataset using scikit-learn 1.8.0 and joblib 1.5.3. Its perfect score on six held-out synthetic examples is only a pipeline smoke test; it is not evidence of real-world defect-detection performance.

To regenerate the model in your own Python environment, activate the project virtual environment and run:

    python scripts/train_model.py

Regenerating locally is recommended if your installed scikit-learn version differs from the version used to create the bundled model.
