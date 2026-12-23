from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from bugfix_agent.ml.huggingface_source import stream_huggingface_dataset
from bugfix_agent.ml.train import train_and_evaluate


def scalar(value: str):
    try:
        return int(value)
    except ValueError:
        return value


def main():
    parser = argparse.ArgumentParser(
        description="Stream multilingual safe/vulnerable code and train/tune the Random Forest classifier."
    )
    parser.add_argument("--dataset", default="mcanoglu/defect-detection")
    parser.add_argument("--split", default="train")
    parser.add_argument("--max-records", type=int, default=10_000)
    parser.add_argument("--code-column", default="code")
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--language-column", default="programming_language")
    parser.add_argument("--safe-label-value", default="1")
    parser.add_argument("--defective-label-value", default="0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-tune", action="store_true", help="Skip RandomizedSearchCV and train baseline Random Forest only.")
    parser.add_argument("--n-iter", type=int, default=8, help="Number of Random Forest parameter combinations to sample.")
    parser.add_argument("--cv-folds", type=int, default=3, help="Stratified cross-validation folds.")
    args = parser.parse_args()

    frame = stream_huggingface_dataset(
        dataset_id=args.dataset,
        split=args.split,
        max_records=args.max_records,
        code_column=args.code_column,
        label_column=args.label_column,
        language_column=args.language_column or None,
        safe_label_value=scalar(args.safe_label_value),
        defective_label_value=scalar(args.defective_label_value),
        random_state=args.seed,
    )
    output = Path("outputs/hf_streamed_training_subset.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)

    summary = train_and_evaluate(output, random_state=args.seed, tune=not args.no_tune, n_iter=args.n_iter, cv_folds=args.cv_folds)
    report = asdict(summary)
    report["language_distribution"] = {
        str(key): int(value) for key, value in frame["language"].value_counts().sort_index().items()
    }
    report["eligible_records_seen_in_stream"] = int(frame.attrs.get("eligible_records_seen", len(frame)))
    report["sampling_method"] = frame.attrs.get("sampling_method", "unknown")
    metrics_path = Path("models/training_metrics.json")
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Sampled {len(frame)} records from {report['eligible_records_seen_in_stream']} eligible records.")
    print(f"Saved multilingual model to models/bug_classifier.joblib; subset saved to {output}.")
    print("The full dataset was streamed, not downloaded as a local archive.")


if __name__ == "__main__":
    main()
