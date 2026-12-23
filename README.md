# Multi-Agent Software Security Vulnerability Detection and Fix Recommendation System

**CN7050 – Intelligent Systems | Coursework implementation prototype**

This project implements the proposed software security-vulnerability detection workflow using a LangGraph controller, two supporting Python agents and one primary machine-learning component.

> **Important:** The bundled training data is synthetic and is included only to demonstrate that the software pipeline runs. Its scores must not be presented as real-world defect-detection performance. For the coursework experiment, prepare a documented and appropriately licensed benchmark dataset and retrain the model.

## 1. System overview

```mermaid
flowchart TD
    A[Developer submits bug report, source code, logs and test information] --> B[Streamlit interface / CSV input]
    B --> C[LangGraph workflow controller]
    C --> D[Planning Agent]
    D -->|validated and prepared record| E[Random Forest ML component]
    E -->|defect prediction and probability| F[Fix and Validation Agent]
    F --> G[Root-cause hypothesis and fix recommendations]
    F --> H[Tree-sitter syntax and AST checks: 9 languages]
    G --> I[Results and human review]
    H --> I
    I --> J[CSV / JSON outputs]
    J -. confirmed fixes can inform future labelled data .-> K[Dataset curation and model retraining]
```

### Main components

1. **Planning Agent** – validates the issue record, normalises fields and prepares the bug report, source code, error log and supplied test information.
2. **Main ML component – Random Forest** – predicts whether an issue is likely to contain vulnerable code (`1`) or safe code (`0`) using TF-IDF text features and Python source-code metrics.
3. **Root Cause Analysis Agent** – inspects multilingual syntax trees, supplied diagnostics and configured heuristic patterns.
4. **Fix and Validation Agent** – checks syntax-tree error nodes, recommends corrective actions and reports what should be tested.
5. **LangGraph controller** – coordinates the components through shared workflow state and records the execution trace.
6. **Streamlit interface** – accepts one issue or a batch CSV, displays the agent outputs and provides downloadable JSON/CSV results.

## 2. What the system does (and does not do)

- The Random Forest performs **binary safe/vulnerable-code prediction**: defective / non-defective.
- The Fix and Validation Agent derives rule-based diagnostic categories such as syntax errors, exception-handling weaknesses, mutable-default risks and selected security concerns. These are not predictions from a separate multi-class ML model.
- Agent 3 uses the `tree-sitter-language-pack` grammars for nine languages. This provides syntax-tree parsing and syntax-error-node detection, not full compiler/type checking or complete security analysis. The ML feature extractor still includes additional Python-specific structural metrics; these are distinct from Agent 3 parser support.
- The system uses Tree-sitter syntax trees for Python, JavaScript, TypeScript, Java, C, C++, PHP, Ruby and Go, plus conservative selected code-pattern rules. It does **not** execute uploaded source code or run uploaded test files.
- Add test output in the **Test results** field. The Fix and Validation Agent will consider the supplied output when preparing its recommendations.
- To validate a suggested correction, the developer should review it, make the change in their own editor and run the project's tests manually in their normal development environment.
- Suggested fixes are guidance only. **No patch is applied automatically.**
- No Docker installation, external LLM or paid API is required.

## 3. Project structure

```text
CN7050_MultiAgent_Bug_Detection_Project/
├── app.py                         # Streamlit interface
├── pyproject.toml                 # Package and dependency configuration
├── requirements.txt
├── data/
│   ├── demo_bug_training.csv      # Synthetic demonstration training data
│   └── example_issues.csv         # Example issue input
├── models/                        # Generated model and training metrics
├── outputs/                       # CLI output location
├── scripts/
│   ├── generate_demo_dataset.py
│   ├── train_model.py
│   └── run_workflow.py
├── src/bugfix_agent/
│   ├── agents/                    # Planning, detection and fix/validation agents
│   ├── ml/                        # Feature extraction and Random Forest training
│   ├── orchestration/             # LangGraph controller and state
│   └── service.py
├── tests/                         # Unit and workflow tests
└── docs/                          # Architecture, datasets and coursework guidance
```

## 4. Setup on macOS

Python 3.10 or newer is required. Python 3.12 is recommended.

```bash
cd CN7050_MultiAgent_Bug_Detection_Project
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"

The project installs `tree-sitter-language-pack` for syntax-tree parsing across the nine configured languages.
```

If editable installation is not required, use:

```bash
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD/src"
```

## 5. Train the Random Forest model

The bundled synthetic dataset can be regenerated and used to check that the training pipeline works:

```bash
python scripts/generate_demo_dataset.py
python scripts/train_model.py
```

The training script:

- checks for the required `source_code` and `label` columns;
- requires both labels (`0` and `1`);
- uses a stratified **70% training / 15% validation / 15% test** split;
- creates TF-IDF features (unigrams and bigrams) and source-code metrics;
- fits the Random Forest classifier;
- saves the model to `models/bug_classifier.joblib`;
- saves split counts, accuracy, precision, recall, F1, confusion matrix and classification report to `models/training_metrics.json`.

The training workflow fits a baseline Random Forest, then tunes the same algorithm with `RandomizedSearchCV` and stratified cross-validation on the training partition only. The held-out test partition is not used for parameter selection. The tuned model is saved for the Streamlit app. The evaluation artifacts include baseline/tuned metrics, confusion matrices, ROC and precision–recall curves, classification reports and language-wise metrics. This is parameter tuning of Random Forest, not a comparison of different ML algorithms.

### Training dataset columns

| Column | Required? | Meaning |
|---|---|---|
| `source_code` | Yes | Python code associated with the issue |
| `label` | Yes | `1` for vulnerable; `0` for safe/non-vulnerable |
| `description` | No | Issue description or bug report |
| `error_log` | No | Exception text or stack trace |
| `test_results` | No | Supplied test result context |
| `expected_behavior` | No | Expected result |
| `actual_behavior` | No | Observed result |
| `language` | No | Language label; defaults to Python |
| `issue_id` | No | Dataset record identifier |

Do not include a test record's reference fix or post-fix code in inference-time features. Keep train, validation and test partitions separated by project or issue where appropriate to reduce leakage.

## 6. Run the application

```bash
streamlit run app.py
```

The model is trained automatically on the bundled synthetic data the first time the application runs if the model artefact does not exist. Replace the demo data with a suitable labelled benchmark before conducting the final academic evaluation.

### Single issue analysis

Open **Single issue analysis**, enter the issue description, source code, error log and any test output, then select **Run multi-agent analysis**. The application displays:

- the Planning Agent's prepared record;
- the Random Forest prediction, probability and confidence;
- the Fix and Validation Agent's root-cause hypothesis, diagnostic categories, static findings and recommendations;
- the LangGraph execution trace;
- a downloadable JSON result.

### Batch CSV analysis

Open **Batch CSV analysis** and upload a CSV containing at least a `source_code` column. The other supported columns are `issue_id`, `description`, `error_log`, `test_results`, `expected_behavior`, `actual_behavior`, `historical_fix` and `language`. The application provides downloadable summary CSV and full JSON traces.

### Input template

The application provides a downloadable CSV template with these columns:

```text
issue_id,description,source_code,error_log,test_results,expected_behavior,actual_behavior,historical_fix,language
```

The issue-analysis input does not require a label. The `label` field is required only when training the supervised classifier.

## 7. Run the workflow from the command line

```bash
python scripts/run_workflow.py data/example_issues.csv --output outputs/workflow_results.json
```

The JSON file contains the prepared record, prediction, fix report, status and agent trace for each issue.

## 8. Run the project's own tests

These tests check the application components; they do not execute code uploaded by a user.

```bash
pytest
```

For a project being analysed by the application, review the recommended correction, update the code in your own development environment and run its test suite manually. Copy relevant test output into the application's **Test results** field for the agent to consider.

## 9. Datasets and academic use

The coursework brief suggests SWE-bench Lite, BugsInPy, ManySStuBs4J and Defects4J. Their formats, languages and licences differ; they are not interchangeable or directly ingested by this prototype without preparation.

- **BugsInPy** is a suitable starting point for this Python AST prototype. Curate records into the training schema and preserve project/bug identifiers.
- **SWE-bench Lite** is a repository-level issue-to-patch benchmark and requires repository checkout, environment setup and issue/patch processing. It is not a simple labelled source-code CSV.
- **Defects4J** and **ManySStuBs4J** are Java-oriented. They require Java parsing and language-specific feature extraction before they can be analysed in the same way by this Python prototype.

See [`docs/DATASET_PREPARATION.md`](docs/DATASET_PREPARATION.md) before converting a benchmark. Record dataset version, licence, selection criteria, preprocessing, label definition, project-level split strategy and excluded records in the coursework report.

## 10. Security, privacy and ethical considerations

- Treat issue descriptions, source code and logs as potentially confidential.
- Do not upload proprietary code, credentials, access tokens or personal data without authorisation.
- The application does not call YouTube, GitHub or external AI services and does not send code to an external model.
- The application does not execute submitted source code or uploaded tests.
- Do not apply a suggested patch automatically. A developer must inspect and approve any correction and run suitable tests.
- Model probabilities are not calibrated confidence guarantees. A low score does not prove code is safe, and a high score does not prove a defect exists.
- Evaluate false positives and false negatives across projects and languages. Do not present metrics from the synthetic demonstration dataset as general performance.
- Preserve dataset licences and follow institutional and repository terms.

## 11. Coursework evidence to capture

Capture screenshots from your own execution and retain the corresponding CSV/JSON outputs. See [`docs/COURSEWORK_EVIDENCE_CHECKLIST.md`](docs/COURSEWORK_EVIDENCE_CHECKLIST.md). Evidence should include the input record, each agent's output, the LangGraph trace, training split and metrics, batch outputs and the three Streamlit tabs.

## 12. Limitations and future work

- Replace the synthetic demonstration dataset with a properly labelled software-defect benchmark.
- Use project-aware or time-aware splitting to reduce data leakage.
- Expand bug-type classification beyond binary safe/vulnerable-code prediction; current diagnostic categories are rule-based.
- Expand and validate language-specific security rules; Tree-sitter parsing alone does not provide full semantic or security analysis.
- Improve root-cause localisation using repository context and test-failure localisation.
- Evaluate per-project precision/recall, calibration, localisation accuracy and patch acceptance rate.
- Consider controlled automated test execution only as future work, with a separately designed security boundary. It is not part of this simplified implementation.
- Add an explicitly curated feedback dataset. The current workflow does not automatically retrain from user actions.

This project is an academic prototype, not a production autonomous repair service.


## Four-agent workflow

1. **Agent 1 – Planning and Data Collection:** validates and prepares issue records.
2. **Agent 2 – Bug Detection and Classification:** uses the Random Forest model for binary safe/vulnerable-code prediction.
3. **Agent 3 – Root Cause Analysis:** inspects multilingual Tree-sitter syntax trees, configured heuristic patterns and supplied error logs.
4. **Agent 4 – Fix Recommendation and Validation:** produces recommendations, syntax status and a review of developer-supplied test output.

LangGraph is the controller, not a fifth agent. The system does not automatically apply patches or execute uploaded code/tests.

## Train from a Hugging Face link without downloading the full dataset

See `docs/HUGGING_FACE_STREAMING.md`. Install the optional dependency with `python -m pip install -e ".[huggingface]"`, then run `python scripts/train_from_huggingface.py --max-records 10000 --seed 42`. The trainer reservoir-samples a bounded multilingual subset across the streamed split, records the language distribution, and saves the trained model and metrics. The full dataset archive is not downloaded. Agent 3 syntax-tree parsing and syntax-error-node checks are configured for all nine languages; some ML structural metrics remain Python-specific.


## 10. Train and tune on the multilingual Hugging Face dataset

Activate the project virtual environment, then run:

```bash
python scripts/train_from_huggingface.py --max-records 40000 --seed 42 --n-iter 8 --cv-folds 3
```

This streams the selected Hugging Face training split, maps the dataset's `0` label to vulnerable and `1` label to safe into the project convention (`0=safe`, `1=vulnerable`), creates a stratified train/validation/test split, and tunes only Random Forest hyperparameters. The tuned classifier is written to `models/bug_classifier.joblib`.

Generated evidence files:

- `models/training_metrics.json` – split counts, baseline/tuned test metrics, classification reports, confusion matrices and best parameters.
- `models/best_parameters.json` – selected Random Forest hyperparameters.
- `outputs/confusion_matrices.png` – baseline and tuned confusion matrices.
- `outputs/roc_curves.png` – ROC curves for both Random Forest models.
- `outputs/precision_recall_curves.png` – precision–recall curves.
- `outputs/language_wise_metrics.csv` – tuned model metrics by programming language.
- `outputs/model_comparison.csv` – baseline versus tuned test metrics.

Open the Streamlit app and select **Model evaluation** to view and download these results. For faster iteration, use a smaller `--max-records` value and/or `--n-iter 5`. Do not use the test set to choose a threshold or parameters. The metrics are evidence for this dataset split, not a guarantee of real-world vulnerability detection. The home-screen SQL injection example is illustrative and is passed to the real model; its prediction is not hardcoded.
