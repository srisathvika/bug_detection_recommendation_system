
# 🛡️ Multi-Agent Software Bug Detection & Fix Recommendation System

An AI-powered software analysis application that combines Machine Learning, static code analysis and multi-agent orchestration to identify potentially vulnerable code, investigate possible root causes and recommend corrective actions.

Built with **Python, LangGraph, Scikit-learn, Tree-sitter and Streamlit**, the system supports individual issue analysis and batch processing across multiple programming languages.

## 🚀 Overview

The system analyses source code alongside issue descriptions, error logs and test results to provide developers with structured diagnostic insights.

It combines a Random Forest classification model with syntax-tree analysis and configurable code-pattern checks. LangGraph coordinates the workflow, manages shared state and maintains an execution trace for each analysis.

The application supports two analysis modes:

- **Single Issue Analysis:** Investigate an individual software issue and receive a structured analysis.
- **Batch Analysis:** Upload a CSV containing multiple software issues and generate downloadable reports.

## ✨ Key Features

- **Multi-agent architecture:** Separates planning, vulnerability detection, root-cause analysis and fix recommendations.
- **Machine Learning classification:** Uses TF-IDF and Random Forest to classify code as potentially vulnerable or safe.
- **Multilingual code analysis:** Uses Tree-sitter syntax parsing for Python, JavaScript, TypeScript, Java, C, C++, PHP, Ruby and Go.
- **Root Cause Analysis:** Examines syntax-tree information, error logs and selected code patterns.
- **Fix recommendations:** Provides suggested corrective actions and testing guidance.
- **LangGraph orchestration:** Coordinates agent execution through shared workflow state.
- **Single issue analysis:** Processes source code, descriptions, error logs and supplied test results.
- **Batch processing:** Analyses multiple issues through CSV uploads.
- **Model evaluation:** Supports classification metrics, confusion matrices, ROC curves, precision-recall curves and language-wise evaluation.
- **Interactive dashboard:** Built with Streamlit, including execution traces and downloadable JSON/CSV results.
- **Local execution:** No paid LLM API or external AI service is required.

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[Developer Input / CSV Upload] --> B[Streamlit Interface]
    B --> C[LangGraph Controller]
    C --> D[Agent 1: Planning and Data Collection]
    D --> E[Agent 2: ML Bug Detection]
    E --> F[Agent 3: Root Cause Analysis]
    F --> G[Agent 4: Fix Recommendation and Validation]
    G --> H[Structured Analysis Results]
    H --> I[Dashboard and JSON / CSV Reports]
```

### Agent Responsibilities

| Component | Responsibility |
|---|---|
| **Agent 1 – Planning and Data Collection** | Validates issue records, normalises input fields and prepares source code, descriptions, error logs and supplied test information. |
| **Agent 2 – Bug Detection and Classification** | Uses a Random Forest model to classify code as potentially vulnerable or safe. |
| **Agent 3 – Root Cause Analysis** | Examines Tree-sitter syntax trees, syntax-error nodes, supplied diagnostics and selected code patterns. |
| **Agent 4 – Fix Recommendation and Validation** | Generates diagnostic categories, corrective recommendations and testing guidance. |
| **LangGraph Controller** | Coordinates workflow execution, manages state transitions and records the agent execution trace. |

## 🧠 Machine Learning Approach

The vulnerability classification component uses a Scikit-learn pipeline combining TF-IDF text features, source-code metrics and a Random Forest classifier.

### Feature Engineering

The system extracts information from source code and issue descriptions, including:

- TF-IDF features using unigrams and bigrams.
- Python-specific structural code metrics.
- Issue descriptions and error-log context.
- Additional structured information supplied with the issue.

### Classification

The Random Forest model performs binary classification:

| Label | Meaning |
|---|---|
| 0 | Safe / non-vulnerable |
| 1 | Vulnerable |

The training workflow supports baseline model evaluation and Random Forest hyperparameter tuning using RandomizedSearchCV and stratified cross-validation.

The tuned model is saved as:

`models/bug_classifier.joblib`

Evaluation artefacts include:

- Accuracy, precision, recall and F1-score.
- Confusion matrices.
- ROC curves.
- Precision-recall curves.
- Classification reports.
- Language-wise evaluation metrics.

The classification model is one component of the system. Root-cause categories and corrective recommendations are generated using separate analysis rules, not a second multi-class ML classifier.

## 🔍 Multilingual Static Code Analysis

Tree-sitter is used to parse source code and inspect syntax-tree structures.

Supported languages:

| Language | Parser Support |
|---|---|
| Python | ✅ |
| JavaScript | ✅ |
| TypeScript | ✅ |
| Java | ✅ |
| C | ✅ |
| C++ | ✅ |
| PHP | ✅ |
| Ruby | ✅ |
| Go | ✅ |

The analysis can identify syntax-error nodes and inspect selected code patterns.

The implementation also includes Python-specific structural metrics for machine-learning feature extraction. Parser support does not imply complete semantic analysis, compiler validation or comprehensive vulnerability detection.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Agent Orchestration | LangGraph |
| Machine Learning | Scikit-learn, Random Forest |
| Text Processing | TF-IDF |
| Static Code Analysis | Tree-sitter, tree-sitter-language-pack |
| Frontend | Streamlit |
| Data Processing | Pandas, NumPy |
| Model Persistence | Joblib |
| Hyperparameter Tuning | RandomizedSearchCV |
| Testing | Pytest |
| Version Control | Git, GitHub |

## 📂 Project Structure

```text
bug_detection_recommendation_system/
│
├── app.py
├── fix_evaluation_metrics.py
├── pyproject.toml
├── requirements.txt
│
├── models/
│   ├── bug_classifier.joblib
│   ├── training_metrics.json
│   └── best_parameters.json
│
├── scripts/
│   ├── generate_demo_dataset.py
│   ├── train_model.py
│   ├── train_from_huggingface.py
│   └── run_workflow.py
│
├── src/
│   └── bugfix_agent/
│       ├── agents/
│       ├── ml/
│       ├── orchestration/
│       └── service.py
│
└── tests/
```

Generated model and evaluation files may vary depending on the training workflow.

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.10 or higher (Python 3.12 recommended).
- pip.
- Internet connection when installing dependencies or streaming a Hugging Face dataset.

### 1. Clone the repository

```bash
git clone https://github.com/srisathvika/bug_detection_recommendation_system.git

cd bug_detection_recommendation_system
```

### 2. Create a virtual environment

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows**

```powershell
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies

Using the project configuration:

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Alternatively, install using the requirements file:

```bash
python -m pip install -r requirements.txt
```

### 4. Launch the application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal, usually:

`http://localhost:8501`

## 🏋️ Model Training

### Option 1: Train using the demonstration dataset

Generate the demonstration data:

```bash
python scripts/generate_demo_dataset.py
```

Train the classifier:

```bash
python scripts/train_model.py
```

The training pipeline:

1. Validates the required dataset columns.
2. Creates stratified training, validation and testing partitions.
3. Extracts TF-IDF features and source-code metrics.
4. Trains the baseline Random Forest classifier.
5. Tunes Random Forest hyperparameters.
6. Evaluates the model on the held-out test partition.
7. Saves the trained model and evaluation artefacts.

**Note:** The bundled demonstration data is synthetic. Its evaluation metrics are useful for verifying the pipeline, not establishing real-world software vulnerability detection performance.

### Option 2: Train using Hugging Face streaming

The project also supports bounded streaming of a multilingual dataset.

Install the optional dependency:

```bash
python -m pip install -e ".[huggingface]"
```

Run the training workflow:

```bash
python scripts/train_from_huggingface.py \
    --max-records 40000 \
    --seed 42 \
    --n-iter 8 \
    --cv-folds 3
```

This workflow streams a bounded sample rather than downloading the complete dataset archive. It prepares the data, trains and tunes the Random Forest model, and generates evaluation artefacts.

## 🖥️ Using the Application

### Single Issue Analysis

1. Open the application in Streamlit.
2. Select **Single Issue Analysis**.
3. Enter the issue description and source code.
4. Add an error log or test output where available.
5. Select **Run Multi-Agent Analysis**.
6. Explore the classification, root-cause analysis, recommendations and workflow trace.
7. Download the structured JSON result.

### Batch CSV Analysis

1. Select **Batch CSV Analysis**.
2. Download the provided input template.
3. Add the software issue records.
4. Upload the completed CSV.
5. Run the multi-agent analysis.
6. Download the summary CSV and detailed JSON results.

### Supported Input Fields

| Field | Required | Description |
|---|---|---|
| issue_id | No | Issue identifier |
| source_code | Yes | Source code associated with the issue |
| description | No | Bug report or issue description |
| error_log | No | Exception details or stack trace |
| test_results | No | Developer-supplied test output |
| expected_behavior | No | Expected system behaviour |
| actual_behavior | No | Observed system behaviour |
| historical_fix | No | Historical fix context |
| language | No | Programming language |

The `label` field is needed for model training, not for normal issue analysis.

## 📊 Evaluation and Outputs

The training and evaluation workflows can generate:

| Output | Description |
|---|---|
| `models/bug_classifier.joblib` | Trained Random Forest model |
| `models/training_metrics.json` | Training and evaluation metrics |
| `models/best_parameters.json` | Selected hyperparameters |
| `outputs/confusion_matrices.png` | Baseline and tuned confusion matrices |
| `outputs/roc_curves.png` | ROC curves |
| `outputs/precision_recall_curves.png` | Precision-recall curves |
| `outputs/language_wise_metrics.csv` | Evaluation by programming language |
| `outputs/model_comparison.csv` | Baseline versus tuned model comparison |

## 🧪 Testing

Run the project's automated tests using:

```bash
pytest
```

The tests validate application components and workflow behaviour. They do not execute source code uploaded for analysis.

## 🔐 Security and Responsible Use

- Treat source code, issue descriptions and error logs as potentially confidential.
- Do not upload proprietary code, credentials, access tokens or personal information without authorisation.
- Uploaded source code is not executed by the application.
- Uploaded test files are not run automatically.
- Suggested fixes are recommendations only; no source-code patches are automatically applied.
- Developers must review recommendations and run appropriate tests in their own development environment.
- Model probabilities are not calibrated guarantees. A high score does not prove a vulnerability, and a low score does not prove code is safe.
- Tree-sitter parsing and heuristic rules do not constitute a complete security audit.
- Validate the system with properly labelled, appropriately licensed benchmark datasets before making performance claims.

## 🔮 Future Improvements

- Improve vulnerability classification with larger, high-quality benchmark datasets.
- Expand language-specific feature extraction.
- Improve root-cause localisation using repository and test-failure context.
- Expand security-pattern detection and validation.
- Improve model calibration and explainability.
- Introduce more comprehensive unit and integration testing.
- Explore controlled automated patch validation with an isolated execution environment.
- Improve workflow observability and diagnostic reporting.

## 👩‍💻 Author

**Sri Sathvika Mudari**

[GitHub](https://github.com/srisathvika) · [LinkedIn](https://linkedin.com/in/srisathvika-mudari)

---

⭐ If you find this project useful, feel free to explore the repository and contribute.
