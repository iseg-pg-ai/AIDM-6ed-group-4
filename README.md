# AIDM-6ed-group-4

End-to-end programmatic MLOps pipeline on AWS SageMaker AI for the **AI Deployment and Monitoring (6th Edition, Group 4)** postgraduate course at ISEG Executive Education.

## Team & Ownership

- **Vitor** — MLOps platform, AWS orchestration (S3, ECR, SageMaker Training/HPO/Endpoints, MLflow Registry, Evidently AI + SNS), custom Docker serving container, CI/CD, and C4 architecture diagrams.
- **José** — Dataset ingestion, schema validation, stratified splitting (`WP-02`), deterministic drift simulation (`WP-04`), and presentation co-authoring (`WP-11`).
- **Raquel** — Preprocessing + binary classifier `sklearn.pipeline.Pipeline`, serialization, evaluation metrics (`WP-03`), and presentation co-authoring (`WP-11`).

Full technical specification, data contracts, work-package boundaries, and execution order live in [`Docs/implementation_plan.md`](Docs/implementation_plan.md).

## Current State

- **Completed:** `WP-00` (repository skeleton, `uv` environment, `Taskfile.yml`, `pre-commit` hooks, GitHub Actions CI, and green-start offline smoke tests).
- **Pending:** `WP-01` through `WP-12` (contracts, ML pipeline, SageMaker jobs, custom inference container, Evidently monitoring, SNS alerting, C4 diagrams, and presentation deck).

## Local Setup

Requires [`uv`](https://docs.astral.sh/uv/) (Python `3.12` is managed automatically via `.python-version`).

```bash
uv sync --locked --dev
cp .env.example .env
```

Optional: install [Task](https://taskfile.dev/) (`task`) to run the unified tasks in `Taskfile.yml`, and install Git pre-commit hooks:

```bash
uv run pre-commit install
```

## Verification Commands

With Task installed:

```bash
task check          # Runs format-check, lint, typecheck, complexity, and test-cov
task format         # Auto-format src/ and tests/
task hooks          # Run all pre-commit hooks across the repo
```

Without Task (direct `uv` equivalents):

```bash
uv run ruff format --check --line-length 120 src tests
uv run ruff check src tests
uv run pyright src tests
uv run complexipy src
uv run pytest --cov=src --cov-branch --cov-report=term-missing --cov-fail-under=85
```

## Git Workflow

- `master` holds the `WP-00` baseline and receives the final release PR from `dev` with the instructor as reviewer.
- All feature work (`WP-01` onward) branches off `dev` as `feat/wp-XX-<slug>` and merges into `dev` via peer-reviewed pull requests with green CI checks.
