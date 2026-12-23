
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from bugfix_agent.service import ensure_model, flatten_result, run_batch
from bugfix_agent.orchestration.workflow import BugDetectionWorkflow


# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------

st.set_page_config(
    page_title="Multi-Agent Security Vulnerability Detection",
    page_icon="🛡️",
    layout="wide",
)

st.title(
    "Multi-Agent Software Security Vulnerability "
    "Detection and Fix Recommendation System"
)


# ---------------------------------------------------------
# SIDEBAR - SYSTEM INFORMATION
# ---------------------------------------------------------

with st.sidebar:
    st.header("System information")

    st.write("**Workflow controller:** LangGraph StateGraph")
    st.write("**Main ML algorithm:** Random Forest classifier (only ML algorithm)")
    st.write("**ML classification:** Multilingual (trained languages supplied by dataset)")
    st.write("**Syntax-tree analysis:** Tree-sitter for 9 languages (when installed)")

    st.info(
        "The classifier distinguishes safe from vulnerable code "
        "in the selected dataset. It is a prioritisation aid, "
        "not proof that code is secure."
    )


# ---------------------------------------------------------
# LOAD MODEL AND WORKFLOW
# ---------------------------------------------------------

try:
    model, first_training = ensure_model()
    workflow = BugDetectionWorkflow(model)

except Exception as exc:
    st.error(f"The model could not be loaded or trained: {exc}")

    st.code(
        "python scripts/generate_demo_dataset.py\n"
        "python scripts/train_model.py"
    )

    st.stop()


if first_training:
    st.success(
        "The demonstration model was trained automatically "
        "on first launch."
    )

    st.warning(
        first_training.get(
            "note",
            "Use a labelled benchmark dataset for meaningful evaluation."
        )
    )


# ---------------------------------------------------------
# DISPLAY WORKFLOW RESULTS
# ---------------------------------------------------------

def show_result(result: dict) -> None:

    if result.get("status") != "completed":

        st.error(
            f"Workflow failed: {result.get('error', 'Unknown error')}"
        )

        st.json(result.get("trace", []))
        return

    prediction = result.get("prediction", {})
    root = result.get("root_cause_report", {})
    fix = result.get("fix_report", {})

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "ML prediction",
        prediction.get("predicted_category", "Unknown")
    )

    col2.metric(
        "Vulnerability probability",
        f"{prediction.get('bug_probability', 0):.1%}"
    )

    col3.metric(
        "Syntax validation",
        fix.get("syntax_validation", {}).get(
            "status", "unknown"
        ).title()
    )

    # Four-agent execution trace

    st.subheader("Four-agent execution trace")

    st.dataframe(
        pd.DataFrame(result.get("trace", [])),
        use_container_width=True,
        hide_index=True
    )

    agent1, agent2, agent3, agent4 = st.tabs([
        "Agent 1 – Planning",
        "Agent 2 – Bug Detection",
        "Agent 3 – Root Cause",
        "Agent 4 – Fix and Validation"
    ])

    # Agent 1

    with agent1:

        st.write(
            "Validates required inputs, normalises optional "
            "fields and prepares a common record."
        )

        st.json(result.get("prepared_record", {}))

    # Agent 2

    with agent2:

        st.write(
            "The Random Forest produces a binary safe/vulnerable "
            "prediction. Project label 0 = safe/non-vulnerable; "
            "project label 1 = vulnerable. Probabilities are "
            "model scores, not certainty. The benchmark reference "
            "label shown on the input form is not used by the classifier."
        )

        st.json(prediction)

    # Agent 3

    with agent3:

        st.write(
            "Uses Tree-sitter syntax trees, language-aware "
            "heuristic rules and supplied error-log patterns "
            "to form root-cause hypotheses."
        )

        for item in root.get("root_cause_hypotheses", []):
            st.markdown(f"- {item}")

        st.write("**Suspected source locations**")

        st.dataframe(
            pd.DataFrame(root.get("suspected_locations", [])),
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            root.get("analysis_notice", "")
        )

    # Agent 4

    with agent4:

        st.write(
            "Produces corrective recommendations and "
            "non-executing validation information."
        )

        for item in fix.get("recommendations", []):
            st.markdown(f"- {item}")

        if fix.get("patch_examples"):

            st.write(
                "**Illustrative correction patterns "
                "(not applied automatically)**"
            )

            for patch in fix["patch_examples"]:
                st.code(patch)

        st.json({
            "syntax_validation": fix.get("syntax_validation"),
            "test_validation": fix.get("test_validation"),
            "human_review_required": fix.get("human_review_required"),
            "patch_applied": fix.get("patch_applied")
        })

        st.info(
            "Uploaded source code and test commands are not executed. "
            "Run tests manually and provide the output for review."
        )

    # Download result

    st.download_button(
        "Download this issue result (JSON)",
        data=json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
            default=str
        ),
        file_name="bug_analysis_result.json",
        mime="application/json"
    )


# ---------------------------------------------------------
# MAIN NAVIGATION TABS
# ---------------------------------------------------------

tab_single, tab_batch, tab_model, tab_about = st.tabs([
    "Single issue analysis",
    "Batch CSV analysis",
    "Model evaluation",
    "Model and limitations"
])


# =========================================================
# TAB 1 - SINGLE SECURITY VULNERABILITY ANALYSIS
# =========================================================

with tab_single:

    st.subheader("Submit a security vulnerability case")


    col1, col2 = st.columns(2)

    with col1:

        issue_id = st.text_input(
            "Issue ID",
            value="JAVA-001"
        )

        description = st.text_area(
            "Security vulnerability description",
            value=(
                "The software uses external input to construct a "
                "pathname intended to identify a file or directory "
                "underneath a restricted parent directory, but does "
                "not properly neutralise special path elements. "
                "This may allow the resolved pathname to escape "
                "the restricted directory. "
            ),
            height=120
        )

        expected = st.text_area(
            "Expected behaviour",
            value=(
                "Externally supplied path components should be "
                "validated and canonicalised so that file access "
                "remains inside the permitted parent directory."
            ),
            height=75
        )

        actual = st.text_area(
            "Actual behaviour",
            value=(
                "The benchmark description reports that special "
                "pathname elements are not adequately neutralised "
                "before the path is resolved."
            ),
            height=75
        )

    with col2:

        language = st.selectbox(
            "Programming language",
            [
                "python",
                "javascript",
                "php",
                "c",
                "c++",
                "java",
                "ruby",
                "go",
                "typescript",
                "other"
            ],
            index=5
        )

        error_log = st.text_area(
            "Error log / stack trace",
            value="",
            height=100
        )

        test_results = st.text_area(
            "Test results (optional)",
            value="",
            height=75
        )

        historical_fix = st.text_area(
            "Historical fix / commit context (optional)",
            height=75
        )

    # Java source code supplied in the dataset

    source_code = st.text_area(
        "Source code",
        value="""void noEncoding() {
    final PathAndQuery res = PathAndQuery.parse("/a?b=c");
    assertThat(res).isNotNull();
    assertThat(res.path()).isEqualTo("/a");
    assertThat(res.query()).isEqualTo("b=c");
}""",
        height=210,

    )


    # Run the four-agent workflow

    if st.button(
        "Run multi-agent analysis",
        type="primary"
    ):

        record = {
            "issue_id": issue_id,
            "description": description,
            "source_code": source_code,
            "language": language,
            "error_log": error_log,
            "test_results": test_results,
            "expected_behavior": expected,
            "actual_behavior": actual,
            "historical_fix": historical_fix
        }

        with st.spinner(
            "Executing Agent 1 → Agent 2 → Agent 3 → Agent 4..."
        ):

            result = workflow.run(record)

        show_result(result)


# =========================================================
# TAB 2 - BATCH CSV ANALYSIS
# =========================================================

with tab_batch:

    st.subheader("Analyse multiple issues from CSV")

    st.markdown(
        "Upload a CSV with at least a `source_code` column. "
        "Other supported columns are `issue_id`, `description`, "
        "`error_log`, `test_results`, `expected_behavior`, "
        "`actual_behavior`, `historical_fix` and `language`."
    )

    template = pd.DataFrame([{
        "issue_id": "BUG-001",
        "description": "Division by zero in calculation",
        "source_code": "def divide(a, b):\n    return a / b",
        "error_log": "ZeroDivisionError",
        "test_results": "Failing test",
        "expected_behavior": "Handle denominator zero",
        "actual_behavior": "Raises exception",
        "historical_fix": "",
        "language": "python"
    }])

    st.download_button(
        "Download CSV template",
        template.to_csv(index=False),
        "bug_issue_template.csv",
        "text/csv"
    )

    uploaded_csv = st.file_uploader(
        "Upload issues CSV",
        type=["csv"],
        key="issue_csv"
    )

    if uploaded_csv is not None:

        if st.button(
            "Analyse uploaded CSV",
            type="primary"
        ):

            try:

                frame = pd.read_csv(
                    uploaded_csv
                ).fillna("")

                with st.spinner(
                    f"Processing {len(frame)} issue(s) through the workflow..."
                ):

                    results = run_batch(
                        workflow,
                        frame
                    )

                flattened = pd.DataFrame([
                    flatten_result(item)
                    for item in results
                ])

                st.dataframe(
                    flattened,
                    use_container_width=True,
                    hide_index=True
                )

                st.download_button(
                    "Download batch results (CSV)",
                    flattened.to_csv(index=False),
                    "bug_analysis_batch.csv",
                    "text/csv"
                )

                st.download_button(
                    "Download full agent traces (JSON)",
                    json.dumps(
                        results,
                        indent=2,
                        ensure_ascii=False,
                        default=str
                    ),
                    "bug_analysis_batch.json",
                    "application/json"
                )

                completed = sum(
                    item.get("status") == "completed"
                    for item in results
                )

                st.success(
                    f"Completed {completed} of {len(results)} "
                    "issue workflow(s)."
                )

            except Exception as exc:

                st.error(
                    f"Could not process the uploaded CSV: {exc}"
                )


# =========================================================
# TAB 3 - MODEL EVALUATION
# =========================================================

with tab_model:

    st.subheader(
        "Random Forest training and test-set evaluation"
    )

    metrics_path = (
        Path(__file__).parent
        / "models"
        / "training_metrics.json"
    )

    if not metrics_path.exists():

        st.warning(
            "No evaluation results found. Train the model "
            "using the command below."
        )

        st.code(
            "python scripts/train_from_huggingface.py "
            "--max-records 40000 --seed 42 "
            "--n-iter 12 --cv-folds 3"
        )

    else:

        metrics = json.loads(
            metrics_path.read_text(
                encoding="utf-8"
            )
        )

        tuned = metrics.get(
            "tuned_test_metrics", {}
        )

        baseline = metrics.get(
            "baseline_test_metrics", {}
        )

        if tuned:

            st.caption(
                "Held-out test set. Values are generated "
                "by your training run."
            )

            m1, m2, m3, m4, m5 = st.columns(5)

            m1.metric(
                "Accuracy",
                f"{tuned.get('accuracy', 0):.3f}"
            )

            m2.metric(
                "Precision",
                f"{tuned.get('precision', 0):.3f}"
            )

            m3.metric(
                "Recall",
                f"{tuned.get('recall', 0):.3f}"
            )

            m4.metric(
                "F1-score",
                f"{tuned.get('f1', 0):.3f}"
            )

            m5.metric(
                "ROC-AUC",
                f"{tuned.get('roc_auc', 0):.3f}"
            )

            st.markdown(
                "**Baseline vs tuned Random Forest**"
            )

            compare_rows = [
                {
                    "Metric": label,
                    "Baseline RF": baseline.get(key),
                    "Tuned RF": tuned.get(key)
                }
                for key, label in [
                    ("accuracy", "Accuracy"),
                    ("precision", "Precision"),
                    ("recall", "Recall"),
                    ("f1", "F1-score"),
                    ("roc_auc", "ROC-AUC"),
                    ("average_precision", "Average precision")
                ]
            ]

            st.dataframe(
                pd.DataFrame(compare_rows),
                use_container_width=True,
                hide_index=True
            )

            st.markdown(
                "**Confusion matrix – tuned Random Forest**"
            )

            cm = tuned.get(
                "confusion_matrix", []
            )

            if cm:

                st.dataframe(
                    pd.DataFrame(
                        cm,
                        index=[
                            "Actual safe",
                            "Actual vulnerable"
                        ],
                        columns=[
                            "Predicted safe",
                            "Predicted vulnerable"
                        ]
                    ),
                    use_container_width=True
                )

            st.markdown(
                "**Classification report**"
            )

            if tuned.get("classification_report"):

                st.dataframe(
                    pd.DataFrame(
                        tuned["classification_report"]
                    ).transpose(),
                    use_container_width=True
                )

            st.markdown(
                "**Hyperparameter search**"
            )

            st.json(
                metrics.get("tuning", {})
            )

            # Display generated evaluation plots

            for image_name, caption in [
                (
                    "confusion_matrices.png",
                    "Baseline and tuned confusion matrices"
                ),
                (
                    "roc_curves.png",
                    "ROC curves"
                ),
                (
                    "precision_recall_curves.png",
                    "Precision–recall curves"
                )
            ]:

                image_path = (
                    Path(__file__).parent
                    / "outputs"
                    / image_name
                )

                if image_path.exists():

                    st.image(
                        str(image_path),
                        caption=caption,
                        use_container_width=True
                    )

            # Language-wise metrics

            language_path = (
                Path(__file__).parent
                / "outputs"
                / "language_wise_metrics.csv"
            )

            if language_path.exists():

                st.markdown(
                    "**Language-wise test performance**"
                )

                st.dataframe(
                    pd.read_csv(language_path),
                    use_container_width=True,
                    hide_index=True
                )

                st.download_button(
                    "Download language-wise metrics CSV",
                    language_path.read_bytes(),
                    "language_wise_metrics.csv",
                    "text/csv"
                )

            # Download evaluation results

            st.download_button(
                "Download full training metrics JSON",
                metrics_path.read_bytes(),
                "training_metrics.json",
                "application/json"
            )

            comparison_path = (
                Path(__file__).parent
                / "outputs"
                / "model_comparison.csv"
            )

            if comparison_path.exists():

                st.download_button(
                    "Download baseline vs tuned CSV",
                    comparison_path.read_bytes(),
                    "model_comparison.csv",
                    "text/csv"
                )

        else:

            st.warning(
                "This metrics file predates the evaluation dashboard. "
                "Retrain to generate tuned comparisons and plots."
            )

            st.json(metrics)

            st.code(
                "python scripts/train_from_huggingface.py "
                "--max-records 40000 --seed 42 "
                "--n-iter 12 --cv-folds 3"
            )


# =========================================================
# TAB 4 - MODEL AND LIMITATIONS
# =========================================================

with tab_about:

    st.subheader(
        "Security classifier scope, training and limitations"
    )

    st.write(
        "The bundled demo dataset is synthetic and is included "
        "only to demonstrate the complete software workflow. "
        "It is not a substitute for labelled examples from "
        "BugsInPy, Defects4J, SWE-bench-derived records or "
        "another justified benchmark."
    )

    metrics_path = (
        Path(__file__).parent
        / "models"
        / "training_metrics.json"
    )

    if metrics_path.exists():

        metrics = json.loads(
            metrics_path.read_text(
                encoding="utf-8"
            )
        )

        st.json(metrics)

    st.markdown(
        "**Training split:** the training script uses a "
        "stratified 70% training / 15% validation / 15% "
        "test split. Exact sample counts are saved in "
        "`models/training_metrics.json`."
    )

    st.markdown(
        "**Limitations:** the Random Forest performs multilingual "
        "binary safe/vulnerable-code classification using the "
        "languages represented in its training data. Tree-sitter "
        "provides syntax-tree parsing and syntax-error-node checks "
        "for nine configured languages. Security checks are "
        "conservative heuristics and are not equivalent to full "
        "compiler diagnostics, type checking, data-flow analysis "
        "or a dedicated security scanner. Candidate patches are "
        "recommendations only and are never applied automatically."
    )

    st.markdown(
        "**Human oversight:** developer review is required "
        "before accepting a proposed correction or changing "
        "production code."
    )
