# Implementation Plan — AI Deployment and Monitoring (Group 4)

Engineering specification for the **AI Deployment and Monitoring (AIDM — 6th Edition, Group 4)** project. Defines the system architecture, code contracts, work-package split, review protocol, execution order, and pre-presentation wipe recovery strategy.

Reference date: 2026-11-30.

Team:
- **Vitor** — MLOps, AWS infrastructure, containerization, CI/CD, monitoring, and C4 architecture.
- **ML Pair (José & Raquel)** — Dataset preparation, simple binary classifier pipeline, evaluation metrics, synthetic drift generator, and presentation deck.

**Status as of 2026-11-30:** `WP-00` (repository skeleton, `uv` environment, `Taskfile.yml`, pre-commit hooks, GitHub Actions CI, and green-start smoke tests) is scaffolded directly on `master` as the baseline commit. `WP-01` through `WP-12` are pending and will branch from `dev`.

---

## 0. Engineering Principles

1. **Contracts first, implementation second.** `src/core/contracts.py` (`WP-01`) is written and merged before any ML or AWS module starts. Both tracks program strictly against those types so work proceeds in parallel with zero merge conflicts.
2. **Clear file ownership boundaries.** Every directory and file has one owner. A work package never edits files owned by another track.
3. **100% offline ML track.** The ML Pair builds, trains locally on synthetic or sample data, and runs `pytest` entirely offline on their laptops — no AWS credentials, Docker daemon, or SageMaker Studio required.
4. **Zero manual AWS Console steps.** Grading evaluates programmatic MLOps architecture and code quality, not predictive accuracy. Any deployment step performed manually through the AWS UI is marked incomplete.
5. **Survive the pre-presentation wipe.** All AWS resources are deleted 4–6 hours before the final presentation. Every cloud artifact (S3 datasets, ECR image, Training Job, short HPO Job, MLflow Registry promotion, SageMaker Endpoint, Evidently reports, SNS alerts) must redeploy cleanly from a blank slate via one programmatic command.
6. **Two-tier Git workflow for grading.** Feature branches (`feat/wp-*`) merge via peer-reviewed PRs into `dev` with green CI. At project freeze, a single release PR from `dev` into `master` is opened with **Andre Castro** as reviewer, containing reviewed commits from every group member.
7. **Clean engineering tone.** Zero emojis across code, docstrings, CLI logs, markdown documentation, commits, and PRs.

---

## 1. Stack & Closed Technical Decisions

| Decision | Choice | Rationale |
| :--- | :--- | :--- |
| Package manager | `uv` + `pyproject.toml` + `uv.lock` | Required by course; deterministic builds and fast Docker layer caching |
| Python version | `>=3.12,<3.13` (pinned in `.python-version`) | Verified stability across `scikit-learn`, `xgboost`, `evidently`, `mlflow`, and SageMaker containers |
| SageMaker SDK | **SDK v2** (`sagemaker>=2.250,<3`) | Matches `aidm6ed` root `pyproject.toml` and `scripts/01..03`. Never mix SDK v2 and v3 imports in the same repository |
| Experiment tracking | `mlflow>=3,<4` + `sagemaker-mlflow>=0.4,<1` | Managed Studio MLflow App (`mlops`); manual logging only (autologging is forbidden by project rules) |
| Monitoring | `evidently>=0.7.20` | Required replacement for deprecated SageMaker Model Monitor / Model Dashboard |
| Config & schemas | `pydantic>=2` + `pydantic-settings>=2` | Fail-fast AWS/MLflow/SNS configuration validation and strict serving JSON contracts |
| Serving API | `fastapi` + `uvicorn` (or `flask` + `gunicorn`) | Clean OpenAPI/Pydantic validation on SageMaker's required port `8080` (`GET /ping`, `POST /invocations`) |
| Task runner | `Taskfile.yml` (`task`) | Single unified runner matching `aidm6ed` across local verification (`task check`) and AWS deployment (`task deploy-all`) |
| Code quality gate | `ruff` + `pyright` + `complexipy` + `pytest` | Matches course CI (`Aula 1` Slide 9) and `aidm6ed` (`complexipy` cognitive complexity + `ruff` + `pytest`) |
| CI/CD | GitHub Actions (`.github/workflows/ci.yml`) | Runs on `pull_request` to `dev`/`master` and `workflow_dispatch` to preserve free monthly runner minutes |

### 1.1 AWS 6th Edition Environment Invariants

All cloud orchestration scripts read these through `src/core/settings.py` (never hardcoded in library code, never committed with secrets):

- **AWS Account:** `778465394420` (`acct.isegedicao6.aws`)
- **AWS Region:** `eu-west-1` (Europe / Ireland)
- **SageMaker Studio Domain:** `pg-applied-ai-ml` (never click *Create domain*)
- **Execution Role:** `arn:aws:iam::778465394420:role/SageMakerTeachingExecutionRole`
- **Compute Instance Type:** `ml.m5.large` for Training Jobs, HPO Jobs, and real-time Endpoints (never leave real-time Endpoints running after dev tests)
- **VPC-Only Docker Rules:**
  - Inside SageMaker Studio, `docker build` requires `--network sagemaker`.
  - Studio's VPC-only validator inspects `FROM` before resolving Docker `ARG` variables and blocks public Docker Hub pulls. The `FROM` line must use the literal private ECR base URI including its exact tag or `@sha256:` digest (e.g., `778465394420.dkr.ecr.eu-west-1.amazonaws.com/aidm6ed-student-cpu-base:<tag>`).
- **SNS Topic Allowlist:** Topic names must match `model-monitoring-alerts-*` (e.g., `model-monitoring-alerts-group4`). Email subscribers must click *Confirm subscription* in their inbox after topic creation (and again after the pre-presentation wipe).

### 1.2 `pytest` Configuration & Offline Testing Invariants

Target configuration in `pyproject.toml` (created in `WP-00`):

```toml
[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["."]
addopts = "-q --strict-markers -m 'not slow'"
markers = [
    "fast: fast offline unit tests (default CI selection)",
    "slow: live AWS / Docker integration smoke tests (deselected by default)",
]

[tool.ruff]
line-length = 120
target-version = "py312"

[tool.pyright]
include = ["src", "tests"]
exclude = [".venv"]
typeCheckingMode = "standard"
pythonVersion = "3.12"
```

Non-negotiable test rules:
1. Default `uv run pytest` runs **100% offline** in under 10 seconds: zero network calls, zero AWS credentials, zero Docker daemon.
2. Tests never write to `data/` or repository root; all temporary files use pytest's `tmp_path` fixture.
3. AWS (`boto3`, `sagemaker`), MLflow, and SNS calls are injected or mocked via lightweight doubles in unit tests. Live cloud verification tests live behind `@pytest.mark.slow`.
4. CI runs branch coverage (`--cov=src --cov-branch --cov-fail-under=85`) and emits JUnit XML (`reports/junit/pytest.xml`).

---

## 2. Repository Structure & File Ownership

```text
AIDM-6ed-group-4/
├── .github/
│   └── workflows/
│       └── ci.yml                  # uv + ruff + pyright + complexipy + pytest  [Vitor]
├── Docs/
│   ├── Class-Material/
│   │   └── AI Deployment and Monitoring - Aula 1.pdf  # Course reference slides
│   ├── implementation_plan.md      # this engineering specification             [Vitor]
│   ├── C4/
│   │   ├── c4_level1.puml          # System Context diagram source + PNG        [Vitor]
│   │   └── c4_level2.puml          # Container diagram source + PNG             [Vitor]
│   └── Presentation/               # Final slide deck (max 30 slides)           [José + Raquel]
├── data/                           # Raw/sample CSV dataset (versioned if small)[José + Raquel]
├── src/
│   ├── __init__.py                 # Package version + logging.NullHandler()    [Vitor]
│   ├── core/                       # Keystone contracts, config, logging        [Vitor]
│   │   ├── __init__.py
│   │   ├── contracts.py            # Shared Pydantic & dataclass contracts      [Vitor]
│   │   ├── settings.py             # Fail-fast pydantic-settings loader         [Vitor]
│   │   └── logging.py              # dictConfig -> sys.stderr                   [Vitor]
│   ├── ml/                         # 100% pure offline ML package               [José + Raquel]
│   │   ├── __init__.py
│   │   ├── data.py                 # Load, validate schema, stratified splits   [José]
│   │   ├── model.py                # sklearn Pipeline, train, joblib save/load  [Raquel]
│   │   ├── evaluate.py             # Binary classification metrics              [Raquel]
│   │   └── drift_data.py           # Deterministic drifted batch generator      [José]
│   ├── training/
│   │   ├── __init__.py
│   │   └── train.py                # SageMaker /opt/ml entrypoint + MLflow      [Vitor]
│   ├── inference/
│   │   ├── __init__.py
│   │   ├── server.py               # FastAPI GET /ping + POST /invocations      [Vitor]
│   │   └── entrypoint.py           # SageMaker `serve` launcher on port 8080    [Vitor]
│   ├── pipelines/                  # Programmatic AWS orchestration (SDK v2)    [Vitor]
│   │   ├── __init__.py
│   │   ├── upload_data.py          # Upload train/val/test/baseline to S3       [Vitor]
│   │   ├── publish_image.py        # ECR repo + lifecycle + docker build/push   [Vitor]
│   │   ├── run_training.py         # Launch SageMaker Training Job              [Vitor]
│   │   ├── run_hpo.py              # Launch short SageMaker HPO Job             [Vitor]
│   │   ├── registry.py             # Register best model + promote @production  [Vitor]
│   │   ├── deploy_endpoint.py      # Deploy Endpoint + live smoke test          [Vitor]
│   │   ├── teardown.py             # Delete Endpoint + EndpointConfig           [Vitor]
│   │   └── deploy_all.py           # Blank-slate 1-command full redeploy        [Vitor]
│   └── monitoring/
│       ├── __init__.py
│       ├── evaluate_monitoring.py  # Evidently v0.7.20+ -> MLflow + S3          [Vitor]
│       └── alerts.py               # SNS topic creation + drift alerting        [Vitor]
├── tests/
│   ├── conftest.py                 # Synthetic DataFrames & fake AWS doubles    [Vitor]
│   ├── test_smoke.py               # Green-start contract & import tests        [Vitor]
│   ├── test_settings.py            # Fail-fast settings & logging tests         [Vitor]
│   ├── test_ml_data.py             # Schema validation & split tests            [José]
│   ├── test_ml_model.py            # Pipeline fit, save/load & OOV tests        [Raquel]
│   ├── test_ml_evaluate.py         # Binary metric computation tests            [Raquel]
│   ├── test_ml_drift_data.py       # Drift shift & schema preservation tests    [José]
│   ├── test_train.py               # /opt/ml training & manual MLflow tests     [Vitor]
│   ├── test_inference.py           # FastAPI TestClient /ping & /invocations    [Vitor]
│   ├── test_pipelines.py           # Mocked S3, ECR, Training, HPO, Registry    [Vitor]
│   └── test_monitoring.py          # Evidently reports & mocked SNS alerts      [Vitor]
├── Dockerfile                      # Literal private ECR FROM + uv --no-dev     [Vitor]
├── .dockerignore                   # Excludes .venv, .env, .git, tests, Docs    [Vitor]
├── .pre-commit-config.yaml         # Local ruff format/check + YAML/TOML hooks  [Vitor]
├── .env.example                    # Template for AWS/MLflow/ECR/SNS env vars   [Vitor]
├── .gitignore
├── .python-version                 # 3.12
├── pyproject.toml
├── Taskfile.yml
├── uv.lock
└── README.md                       # Architecture overview & redeploy runbook   [Vitor + Pair]
```

### 2.1 `.dockerignore` Baseline

Keep the container image lean and prevent credentials or dev artifacts from leaking into ECR:

```text
.git/
.github/
.venv/
.pytest_cache/
.ruff_cache/
.env
*.pdf
Docs/
tests/
reports/
__pycache__/
*.py[cod]
```

---

## 3. Keystone Data Contracts (`src/core/contracts.py`)

This file is the coordination keystone between Vitor and the ML Pair. Vitor writes it in `WP-01` immediately after the team confirms the dataset columns and chosen binary classifier (recommended: airline passenger satisfaction from `6ed-MALE-grupo4`, target `0` / `1`, with `RandomForestClassifier` or `XGBClassifier`).

**Golden rule:** If any work package needs a new field or schema change in `src/core/contracts.py`, coordinate with Vitor first so both sides stay synchronized.

```python
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

# Populated and frozen in WP-01 once dataset is locked:
TARGET_COLUMN: str = "target"
NUMERIC_FEATURES: tuple[str, ...] = (...)
CATEGORICAL_FEATURES: tuple[str, ...] = (...)
FEATURE_COLUMNS: tuple[str, ...] = (*NUMERIC_FEATURES, *CATEGORICAL_FEATURES)


class ModelHyperparameters(BaseModel):
    """Hyperparameters shared by local training, SageMaker Training Jobs, and HPO."""

    model_config = ConfigDict(frozen=True)

    n_estimators: int = Field(default=100, ge=10, le=500)
    max_depth: int = Field(default=6, ge=2, le=20)
    learning_rate: float = Field(default=0.1, gt=0.0, le=1.0)
    random_state: int = 42


class EvaluationMetrics(BaseModel):
    """Canonical binary classification metrics logged to MLflow and HPO stdout."""

    model_config = ConfigDict(frozen=True)

    accuracy: float = Field(ge=0.0, le=1.0)
    precision: float = Field(ge=0.0, le=1.0)
    recall: float = Field(ge=0.0, le=1.0)
    f1: float = Field(ge=0.0, le=1.0)
    roc_auc: float = Field(ge=0.0, le=1.0)


class PredictionRequest(BaseModel):
    """JSON payload accepted by POST /invocations on the SageMaker Endpoint."""

    model_config = ConfigDict(extra="forbid")

    instances: list[dict[str, float | int | str]] = Field(min_length=1)


class PredictionResponse(BaseModel):
    """JSON payload returned by POST /invocations."""

    predictions: list[Literal[0, 1]]
    probabilities: list[float]


class MonitoringSummary(BaseModel):
    """Structured output of Evidently drift and model quality checks."""

    model_config = ConfigDict(frozen=True)

    dataset_drift_detected: bool
    drifted_columns_count: int = Field(ge=0)
    drifted_columns_share: float = Field(ge=0.0, le=1.0)
    classification_f1: float | None = Field(default=None, ge=0.0, le=1.0)
    classification_roc_auc: float | None = Field(default=None, ge=0.0, le=1.0)
    alert_triggered: bool


@dataclass(frozen=True, slots=True)
class DatasetSplits:
    """Stratified dataset splits carrying validated feature and target columns."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    feature_columns: tuple[str, ...]
    target_column: str
```

---

## 4. Pipeline Interface & Data Flow

```text
Raw CSV (data/)
  │
  ├─ [ML Pair] src.ml.data.load_raw_dataset() -> validate_schema() -> split_dataset() -> DatasetSplits
  │
  ├─ [Vitor]   src.pipelines.upload_data -> S3 (train.csv, validation.csv, test.csv, baseline.csv)
  │
  ├─ [Vitor]   src.pipelines.publish_image -> ECR (custom Dockerfile built from private base image)
  │
  ├─ [Vitor]   src.pipelines.run_training / run_hpo (ml.m5.large)
  │               └─ runs src/training/train.py inside SageMaker
  │                     ├─ calls [ML Pair] src.ml.model.train_model() + save_model()
  │                     ├─ calls [ML Pair] src.ml.evaluate.evaluate_classifier()
  │                     ├─ prints `validation:roc_auc=...` & `validation:f1=...` for HPO regex
  │                     └─ logs params, metrics, tags, Dataset inputs, ModelSignature manually to MLflow
  │
  ├─ [Vitor]   src.pipelines.registry -> registers best HPO model in MLflow Model Registry
  │               └─ sets aliases `@candidate` / `@challenger` -> promotes `@production`
  │
  ├─ [Vitor]   src.pipelines.deploy_endpoint -> SageMaker Endpoint (custom ECR image + S3 model.tar.gz)
  │               └─ serves src/inference/server.py (GET /ping, POST /invocations on :8080)
  │
  └─ [Vitor]   src.monitoring.evaluate_monitoring + alerts
                  ├─ calls [ML Pair] src.ml.drift_data.generate_drifted_dataset()
                  ├─ invokes live Endpoint on drifted batch
                  ├─ runs Evidently v0.7.20+ (DataDriftPreset, DataSummaryPreset, ClassificationPreset)
                  ├─ logs sanitized metrics + HTML/JSON artifacts to MLflow & S3
                  └─ publishes alert via AWS SNS (`model-monitoring-alerts-*`)
```

---

## 5. Work Packages

| ID | Title | Owner | Depends On | Branch | Primary Files | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **WP-00** | Repo skeleton, `uv`, CI, `Taskfile.yml`, `pre-commit` | Vitor | — | `master` (bootstrap) | `pyproject.toml`, `.python-version`, `.pre-commit-config.yaml`, `Taskfile.yml`, `.github/workflows/ci.yml`, `tests/conftest.py`, `tests/test_smoke.py` | done |
| **WP-01** | Keystone contracts, fail-fast settings & logging | Vitor | WP-00 | `feat/wp-01-core` | `src/core/contracts.py`, `src/core/settings.py`, `src/core/logging.py`, `tests/test_settings.py` | pending |
| **WP-02** | Dataset ingestion, schema validation & splits | **José** | WP-01 | `feat/wp-02-ml-data` | `data/`, `src/ml/data.py`, `tests/test_ml_data.py` | pending |
| **WP-03** | Preprocessing + binary classifier `Pipeline` & evaluation | **Raquel** | WP-01, WP-02 | `feat/wp-03-ml-model` | `src/ml/model.py`, `src/ml/evaluate.py`, `tests/test_ml_model.py`, `tests/test_ml_evaluate.py` | pending |
| **WP-04** | Deterministic drifted dataset generator | **José** | WP-02 | `feat/wp-04-drift-data` | `src/ml/drift_data.py`, `tests/test_ml_drift_data.py` | pending |
| **WP-05** | SageMaker training entrypoint + manual MLflow logging | Vitor | WP-01 (integrates WP-03) | `feat/wp-05-sagemaker-train` | `src/training/train.py`, `tests/test_train.py` | pending |
| **WP-06** | Custom inference server, `Dockerfile` & ECR publish | Vitor | WP-01 | `feat/wp-06-inference-container` | `src/inference/server.py`, `src/inference/entrypoint.py`, `Dockerfile`, `.dockerignore`, `src/pipelines/publish_image.py`, `tests/test_inference.py` | pending |
| **WP-07** | S3 upload, Training Job, short HPO Job & MLflow Registry | Vitor | WP-05, WP-06 | `feat/wp-07-train-hpo-registry` | `src/pipelines/upload_data.py`, `src/pipelines/run_training.py`, `src/pipelines/run_hpo.py`, `src/pipelines/registry.py`, `tests/test_pipelines.py` | pending |
| **WP-08** | Programmatic Endpoint deployment, smoke test & teardown | Vitor | WP-06, WP-07 | `feat/wp-08-endpoint` | `src/pipelines/deploy_endpoint.py`, `src/pipelines/teardown.py`, `tests/test_deploy.py` | pending |
| **WP-09** | Evidently v0.7.20+ monitoring & SNS alerting | Vitor | WP-04, WP-08 | `feat/wp-09-monitoring-sns` | `src/monitoring/evaluate_monitoring.py`, `src/monitoring/alerts.py`, `tests/test_monitoring.py` | pending |
| **WP-10** | Blank-slate 1-command orchestrator & wipe rehearsal | Vitor | WP-07..09 | `feat/wp-10-orchestrator` | `src/pipelines/deploy_all.py`, `Taskfile.yml`, `README.md` | pending |
| **WP-11** | Presentation deck (max 30 slides) & domain narrative | **José + Raquel** | WP-03, WP-09 | `feat/wp-11-presentation` | `Docs/Presentation/` | pending |
| **WP-12** | C4 Level 1 & Level 2 diagrams + final `dev -> master` PR | Vitor (+ Pair review) | WP-10, WP-11 | `feat/wp-12-c4-docs` | `Docs/C4/c4_level1.puml`, `Docs/C4/c4_level2.puml`, rendered PNGs | pending |

---

## 6. Detailed Specification — ML Pair Packages (`WP-02`, `WP-03`, `WP-04`, `WP-11`)

General rules for every ML Pair work package:
- Branch from `dev`: `feat/wp-XX-<slug>`. Target diff size <= 250–300 net lines per PR.
- Include a top-level module docstring with `Ref: Docs/implementation_plan.md, section 6, WP-XX.` and Google-style docstrings in English on all public functions.
- Never call `print()` in library functions (use `logging.getLogger(__name__)`). Never import `boto3`, `sagemaker`, or `mlflow` inside `src/ml/`.
- Run `task check` (formatting, lint, typecheck, cognitive complexity, offline tests) before opening a PR into `dev`.

---

### WP-02 — Dataset Ingestion, Validation & Splits (`src/ml/data.py`)

**Owner:** José | **Branch:** `feat/wp-02-ml-data` | **Depends on:** `WP-01`

**Signatures to implement:**

```python
class DatasetValidationError(ValueError):
    """Raised when an input DataFrame violates the expected feature or target contract."""


def validate_schema(df: pd.DataFrame, *, require_target: bool = True) -> list[str]:
    """Return a list of schema violations; an empty list means the DataFrame is valid.

    Checks:
    - Non-empty DataFrame (at least 1 row).
    - All FEATURE_COLUMNS are present.
    - When require_target is True: TARGET_COLUMN is present, contains no nulls, and has
      only binary integer values in {0, 1}.
    - No feature column is 100% null.
    """


def load_raw_dataset(path: Path) -> pd.DataFrame:
    """Load raw CSV, drop non-feature identifier columns, encode target to int {0, 1},
    and raise DatasetValidationError if validate_schema fails.
    """


def split_dataset(
    df: pd.DataFrame,
    *,
    test_size: float = 0.2,
    val_size: float = 0.2,
    random_state: int = 42,
) -> DatasetSplits:
    """Perform a deterministic stratified train / validation / test split.

    Does not mutate the input DataFrame. Resets indexes on all returned splits.
    """
```

**Acceptance criteria (`tests/test_ml_data.py`):**
- Uses synthetic CSVs created in `tmp_path` (never mutates `data/`).
- Covers valid loading, missing feature column, non-binary target values, empty CSV, all-null column, non-mutating split, exact split proportions, stratified class balance, and deterministic repeatability with identical `random_state`.

---

### WP-03 — Binary Classifier Pipeline & Evaluation (`src/ml/model.py`, `src/ml/evaluate.py`)

**Owner:** Raquel | **Branch:** `feat/wp-03-ml-model` | **Depends on:** `WP-01`, `WP-02`

**Critical invariant:** All preprocessing (`SimpleImputer`, `StandardScaler`, `OneHotEncoder(handle_unknown="ignore")`) **must** live inside a single `sklearn.pipeline.Pipeline` together with the binary classifier. When the inference container loads `model.joblib`, it passes raw feature rows directly into `model.predict()` and `model.predict_proba()` without any duplicate preprocessing code.

**Signatures to implement in `src/ml/model.py`:**

```python
def build_pipeline(params: ModelHyperparameters) -> Pipeline:
    """Construct an unfitted sklearn Pipeline (ColumnTransformer + binary classifier)."""


def train_model(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    params: ModelHyperparameters,
) -> Pipeline:
    """Validate input columns, build the pipeline, fit on training data, and return it."""


def save_model(model: Pipeline, output_path: Path) -> Path:
    """Create parent directories if needed, serialize via joblib, and return output_path."""


def load_model(model_path: Path) -> Pipeline:
    """Load a serialized sklearn Pipeline from disk; raise FileNotFoundError if missing."""
```

**Signatures to implement in `src/ml/evaluate.py`:**

```python
def evaluate_classifier(
    model: Pipeline,
    x_eval: pd.DataFrame,
    y_eval: pd.Series,
) -> EvaluationMetrics:
    """Compute binary accuracy, precision, recall, f1, and roc_auc using predict_proba[:, 1]."""
```

**Acceptance criteria (`tests/test_ml_model.py`, `tests/test_ml_evaluate.py`):**
- Fits on a small (~60–100 row) synthetic DataFrame in under 1 second.
- Verifies `save_model` -> `load_model` round-trip produces identical predictions and probabilities.
- Verifies an unseen categorical string at inference time does not crash (`handle_unknown="ignore"`).
- Verifies `evaluate_classifier` returns a valid `EvaluationMetrics` object with all metrics in `[0.0, 1.0]` and exact expected values on a deterministic mock/perfect classifier.

---

### WP-04 — Synthetic Drift Generator (`src/ml/drift_data.py`)

**Owner:** José | **Branch:** `feat/wp-04-drift-data` | **Depends on:** `WP-02`

**Signatures to implement:**

```python
def generate_drifted_dataset(
    reference_df: pd.DataFrame,
    *,
    severity: float = 1.0,
    random_state: int = 42,
) -> pd.DataFrame:
    """Return a non-destructive copy of reference_df with controlled distribution shift.

    Shifts selected numeric features (e.g., mean offset scaled by severity * std) and
    perturbs categorical proportions while keeping all columns valid under validate_schema().
    """
```

**Acceptance criteria (`tests/test_ml_drift_data.py`):**
- Original `reference_df` is never mutated.
- Output passes `validate_schema(drifted, require_target=...)` with zero errors.
- Higher `severity` produces measurable shifts in numeric feature means/distributions so Evidently `DataDriftPreset` reliably triggers drift detection.
- Deterministic for a fixed `random_state`.

---

### WP-11 — Presentation Deck (`Docs/Presentation/`)

**Owners:** José + Raquel | **Branch:** `feat/wp-11-presentation` | **Depends on:** `WP-03`, `WP-09`

Maximum 30 slides (or structured README/doc as permitted), emailed to `andre.castro@iseg.ulisboa.pt`:
1. Business framing & why a simple tabular binary classifier fits an MLOps-focused architecture.
2. Dataset overview, validation rules, and baseline binary metrics (`WP-02` / `WP-03`).
3. C4 Level 1 (System Context) and Level 2 (Container) diagrams (produced in `WP-12`).
4. Programmatic AWS pipeline (S3 -> ECR -> Training & short HPO -> MLflow Registry -> SageMaker Endpoint).
5. Code quality, testing pyramid (`pytest` offline + `ruff` + `pyright` + `complexipy`), and GitHub Actions CI.
6. Live monitoring & alerting evidence (Evidently HTML report screenshots, MLflow run comparison, SNS email alert).
7. Production deployment strategies trade-offs (Blue/Green, Canary, Shadow, A/B — linking back to `Aula 1` slides 53–60) and lessons from the 4–6h wipe stress test.

---

## 7. Detailed Specification — Vitor's Packages (`WP-00`, `WP-01`, `WP-05`–`WP-10`, `WP-12`)

- **WP-00 (Skeleton & CI):**
  - Configure `pyproject.toml`, `.python-version` (`3.12`), `.pre-commit-config.yaml` (local `uv run ruff`), `.env.example`, and `Taskfile.yml` (`task check`, `task format`, `task lint`, `task typecheck`, `task complexity`, `task test`, plus cloud tasks).
  - `.github/workflows/ci.yml` modeled on `Aula 1` Slide 9: `actions/checkout`, `astral-sh/setup-uv`, `actions/setup-python` reading `.python-version`, `uv sync --locked --dev`, `uv run ruff check .`, `uv run pyright src tests`, `uv run complexipy src`, and `uv run pytest -m "not slow" --cov=src --cov-branch --cov-fail-under=85 --junitxml=reports/junit/pytest.xml`. Trigger on `pull_request` and `workflow_dispatch`.
  - Include `tests/conftest.py` and `tests/test_smoke.py` for an immediate green baseline.

- **WP-01 (Core Contracts, Fail-Fast Settings & Logging):**
  - `src/core/contracts.py`: Pydantic models and `DatasetSplits` (Section 3).
  - `src/core/settings.py`: `pydantic_settings.BaseSettings` (`frozen=True`, `extra="ignore"`). Unlike local academic configs, **fail fast** with `ValidationError` when required cloud identifiers (`aws_region`, `sagemaker_role_arn`, `mlflow_tracking_arn`, `ecr_repository_name`, `sns_topic_name`) are missing or malformed (e.g., validate `sns_topic_name.startswith("model-monitoring-alerts-")`). Expose `load_settings()` for test isolation and `@lru_cache(maxsize=1) get_settings()` for runtime.
  - `src/core/logging.py`: `dictConfig` logging to `sys.stderr`, `LOG_LEVEL` env var, `NullHandler` in `src/__init__.py`.

- **WP-05 (SageMaker Training Script & Manual MLflow — `src/training/train.py`):**
  - Reads `/opt/ml/input/data/train/train.csv` and `/opt/ml/input/data/validation/validation.csv` (overridable via CLI flags for local unit tests).
  - Calls `src.ml.model.train_model` + `save_model` to `/opt/ml/model/model.joblib` and `src.ml.evaluate.evaluate_classifier`.
  - Emits HPO-parseable metrics to stdout: `validation:roc_auc=<val>` and `validation:f1=<val>`.
  - **Manual MLflow logging only (zero `autolog`):** sets `mlflow.set_tracking_uri(tracking_arn)` and experiment, logs `mlflow.log_params`, `mlflow.log_metrics`, `mlflow.set_tags`, dataset lineage (`mlflow.data.from_pandas` + `mlflow.log_input`), explicit `ModelSignature`, and `mlflow.sklearn.log_model(..., name="model")` (using `name=`, not deprecated `artifact_path`, and omitting unsupported `flush`).

- **WP-06 (Custom Container & Inference Server — `src/inference/`, `Dockerfile`, `src/pipelines/publish_image.py`):**
  - `src/inference/entrypoint.py`: verifies `sys.argv[1:] == ["serve"]` and execs `uvicorn` (or `gunicorn`) bound to `0.0.0.0:8080`.
  - `src/inference/server.py`: FastAPI app loading `/opt/ml/model/model.joblib` via `src.ml.model.load_model`, serving `GET /ping` (returns 200 when model loads, 500 otherwise) and `POST /invocations` (validates `PredictionRequest`, returns `PredictionResponse`).
  - `Dockerfile`: starts with literal private ECR base URI (`FROM 778465394420.dkr.ecr.eu-west-1.amazonaws.com/aidm6ed-student-cpu-base:<tag>`), copies `pyproject.toml` + `uv.lock`, runs `uv sync --locked --no-dev --no-install-project`, copies `src/`, sets non-root user, `EXPOSE 8080`, `ENTRYPOINT ["python", "-m", "src.inference.entrypoint"]`.
  - `src/pipelines/publish_image.py`: idempotently ensures ECR repository exists (with 5-image lifecycle policy), authenticates Docker to ECR, builds with `--network sagemaker` (configurable for local smoke test), and pushes tagged image.

- **WP-07 (Programmatic S3 Upload, Training, Short HPO & Registry — `src/pipelines/`):**
  - `upload_data.py`: calls `src.ml.data` and uploads `train.csv`, `validation.csv`, `test.csv`, and `baseline.csv` to deterministic S3 prefixes.
  - `run_training.py`: launches one `sagemaker.estimator.Estimator` (or `SKLearn`) on `ml.m5.large` using the group ECR image and `MLFLOW_TRACKING_ARN` env var.
  - `run_hpo.py`: wraps the estimator in `HyperparameterTuner` (`Bayesian`, `max_jobs=4`, `max_parallel_jobs=2`, maximizing `validation:roc_auc` via stdout regex) so it finishes within minutes.
  - `registry.py`: registers the winning model version via `mlflow.register_model`, attaches evaluation/lineage tags (`client.set_model_version_tag`), and assigns Model Registry **aliases** (`@candidate`, `@challenger`, `@production` via `client.set_registered_model_alias`).

- **WP-08 (Endpoint Deployment & Teardown — `src/pipelines/deploy_endpoint.py`, `teardown.py`):**
  - Idempotently creates SageMaker Model (`Image` = group ECR URI, `ModelDataUrl` = best HPO `S3ModelArtifacts`), EndpointConfig (`ml.m5.large`, `InitialInstanceCount=1`), and Endpoint (updates if existing).
  - Invokes the live Endpoint via `sagemaker-runtime` with a sample payload and validates the `PredictionResponse` schema.
  - `teardown.py`: cleanly deletes Endpoint, EndpointConfig, and optional SageMaker Model after dev sessions to prevent idle billing.

- **WP-09 (Evidently AI Monitoring & SNS Alerting — `src/monitoring/`):**
  - `evaluate_monitoring.py`: calls `src.ml.drift_data.generate_drifted_dataset`, scores the drifted batch through the live Endpoint (or injected predictor in tests), runs Evidently v0.7.20+ `DataDriftPreset()`, `DataSummaryPreset()`, and `ClassificationPreset()` (with `DataDefinition(classification=[BinaryClassification(...)])`).
  - Sanitizes Evidently metric names (splitting on `'('` to avoid MLflow invalid-character errors), logs scalar metrics + HTML/JSON report artifacts to the same MLflow experiment and to S3, and returns `MonitoringSummary`.
  - `alerts.py`: idempotently creates SNS topic matching `model-monitoring-alerts-<group>`, subscribes configured email recipients (checking for `PendingConfirmation` and warning/failing clearly if unconfirmed), and publishes a structured drift/degradation alert when thresholds are breached.

- **WP-10 (Blank-Slate Orchestrator — `src/pipelines/deploy_all.py`):**
  - Executes the full chain end-to-end with deterministic naming and zero manual steps:
    `upload_data -> publish_image -> run_training -> run_hpo -> registry -> deploy_endpoint -> evaluate_monitoring -> alerts`.
  - Rehearse a simulated wipe: run `task teardown`, delete test resources, run `task deploy-all`, confirm the SNS subscription email immediately, and verify total runtime stays under ~25 minutes.

- **WP-12 (C4 Diagrams — `Docs/C4/`):**
  - Author **only** C4 Level 1 (System Context) and Level 2 (Container) in PlantUML (`.puml`) and export clean PNGs, covering Data Scientist/User, GitHub Actions CI, S3, ECR, SageMaker Training/HPO/Endpoint, Managed MLflow, Evidently Monitoring, and AWS SNS.

---

## 8. Git Workflow & Review Protocol

### 8.1 Branching Rules

- `master`: stays clean until final project submission; receives the final reviewed PR `dev -> master` with **Andre Castro** as reviewer.
- `dev`: integration branch; all feature branches merge here via peer-reviewed PRs.
- Feature branches: `feat/wp-02-ml-data`, `feat/wp-03-ml-model`, `fix/<short-description>`.
- Commits: small, imperative English messages (`Add stratified dataset split and schema validator`). Every member commits under their own Git author identity.

### 8.2 PR Review Checklist (Required on Every PR into `dev`)

- [ ] All public functions/classes have type hints and Google-style docstrings in English.
- [ ] Zero `print()` calls in library modules (`src/ml/`, `src/core/`, `src/monitoring/`).
- [ ] Zero direct `os.getenv` calls outside `src/core/settings.py`.
- [ ] Zero hardcoded secrets, ARNs, or absolute local paths.
- [ ] Unit tests cover acceptance criteria, run 100% offline, and write temporary files only to `tmp_path`.
- [ ] `task check` (`ruff format --check`, `ruff check`, `pyright`, `complexipy`, `pytest`) passes locally and in GitHub Actions CI.
- [ ] Diff stays strictly within the work package's owned files.
- [ ] Zero emojis anywhere in code, tests, docs, or PR text.

### 8.3 Failing Test Rule

Never delete or weaken assertions to make CI green. Diagnose whether the code or the test assumption is wrong; fix the root cause and keep regression tests intact.

---

## 9. Ordered Execution Sequence

```text
STEP 1 — Team Alignment (15 min)
  Confirm dataset (e.g. airline passenger satisfaction from 6ed-MALE-grupo4),
  exact feature columns, and chosen binary classifier (XGBoost or RandomForest).

STEP 2 — Vitor Unblocks the Team
  Vitor: WP-00 (skeleton + CI + Taskfile) -> committed to `master`, branch `dev` created from `master`
  Vitor: WP-01 (contracts.py + settings.py + logging.py) -> PR to `dev`
  Pair session (30 min): verify José and Raquel can run `uv sync` and `task check`.

STEP 3 — Parallel Development (Zero Blocking)
  ML Pair:  José:   WP-02 (src/ml/data.py) -> PR to `dev`
            Raquel: WP-03 (src/ml/model.py + evaluate.py) -> PR to `dev`
            José:   WP-04 (src/ml/drift_data.py) -> PR to `dev`

  Vitor:    WP-05 (src/training/train.py + manual MLflow, initially stubbed) -> PR to `dev`
            WP-06 (FastAPI server + Dockerfile + ECR publish) -> PR to `dev`
            WP-07 (S3 upload + Training + short HPO + MLflow Registry) -> PR to `dev`

STEP 4 — Live AWS Integration (Once WP-03 & WP-04 Merge to `dev`)
  Vitor:    Wire WP-05/06/07 directly to `src.ml.*`
            WP-08 (Endpoint deploy + live /invocations test + teardown) -> PR to `dev`
            WP-09 (Evidently v0.7.20+ drift/quality + MLflow + SNS alerts) -> PR to `dev`

STEP 5 — Wipe Stress Test & Final Deliverables
  Vitor:    WP-10 (`task deploy-all` blank-slate rehearsal; verify < 25 min) -> PR to `dev`
            WP-12 (C4 Level 1 & Level 2 diagrams) -> PR to `dev`
  ML Pair:  WP-11 (Slides <= 30 with real MLflow, Evidently, and SNS screenshots — José & Raquel) -> PR to `dev`

STEP 6 — Final Freeze & Submission
  All 3:    Verify CI green on `dev` and commits from all members.
            Open final PR `dev -> master` with Andre Castro as reviewer.
            Email presentation slides to andre.castro@iseg.ulisboa.pt.
            On presentation day (after the 4-6h wipe): run `task deploy-all`,
            immediately click "Confirm subscription" on the SNS email, and verify live Endpoint.
```

---

## 10. Risks & Mitigations

| Risk | Impact | Mitigation |
| :--- | :--- | :--- |
| 4–6h pre-presentation AWS wipe deletes SNS topic | Drift alert email fails to deliver during demo | `deploy_all` recreates topic + subscriptions; team immediately confirms the AWS SNS email before triggering the demo alert |
| Student IAM `ecr:CreateRepository` guardrail | Image publish fails inside Studio | Wait for instructor's `student-guardrails.yaml` fix; verify ECR repository name prefix in Phase 1 before `WP-06` |
| Studio VPC-only `FROM` validator rejects Docker `ARG` | `docker build` fails inside Studio | Write the literal private ECR base URI + tag/digest on line 1 of `Dockerfile` and build with `--network sagemaker` |
| Mixing SageMaker SDK v2 and v3 | Broken imports across scripts | Lock `sagemaker>=2.250,<3` in `pyproject.toml` and reject v3 imports in code review |
| Evidently metric names contain `(` and `)` | MLflow raises invalid metric name error | Sanitize metric names by stripping everything from `'('` onward before calling `mlflow.log_metric` |
| Idle real-time Endpoint left running | Burns shared course AWS credits | Always run `task teardown` after dev tests; keep `--delete-after-test` option in `deploy_endpoint.py` |
| HPO job configured too large | Exceeds `ml.m5.large` quota or time window | Cap HPO at `max_jobs=4, max_parallel_jobs=2` on `ml.m5.large` |
| Colleague blocked on tooling/git | Silent schedule slip | Run a 30-minute onboarding sync right after `WP-01`; escalate blockers within 30 minutes |

---

## 11. Project Acceptance Gate (Definition of Done)

The project is complete when all items below hold simultaneously:

1. `task check` passes offline in under 10 seconds (`ruff format --check`, `ruff check`, `pyright`, `complexipy`, `pytest -m "not slow" --cov=src --cov-branch --cov-fail-under=85`).
2. GitHub Actions CI is green on `dev` and on the final `dev -> master` PR.
3. Running `task teardown` followed by `task deploy-all` from a blank AWS slate succeeds with zero manual AWS Console steps: builds/pushes custom ECR image, uploads data to S3, completes a Training Job and short HPO Job on `ml.m5.large`, logs manually to MLflow and promotes `@production` in the Model Registry, deploys and invokes the live SageMaker Endpoint, logs Evidently drift + classification reports to MLflow, and delivers an SNS alert via `model-monitoring-alerts-*`.
4. Git history shows reviewed feature-branch PRs and substantive commits from all team members.
5. C4 Level 1 (System Context) + Level 2 (Container) diagrams and presentation slides (<= 30) are complete and ready to email.
