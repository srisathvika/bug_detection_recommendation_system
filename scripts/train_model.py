from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from bugfix_agent.ml.train import DEFAULT_DATASET, DEFAULT_METRICS, DEFAULT_MODEL, train_and_evaluate

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and tune the Random Forest vulnerability classifier.")
    parser.add_argument("--no-tune", action="store_true", help="Train baseline Random Forest without parameter search.")
    parser.add_argument("--n-iter", type=int, default=8)
    parser.add_argument("--cv-folds", type=int, default=3)
    args = parser.parse_args()
    summary = train_and_evaluate(DEFAULT_DATASET, DEFAULT_MODEL, DEFAULT_METRICS,
                                 tune=not args.no_tune, n_iter=args.n_iter, cv_folds=args.cv_folds)
    print(json.dumps(asdict(summary), indent=2))
    print(f"\\nSaved model: {DEFAULT_MODEL}")
    print(f"Saved metrics: {DEFAULT_METRICS}")
