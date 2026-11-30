"""Green-start smoke tests verifying environment, packaging layout, and core imports.

This module proves that the virtual environment, pytest discovery, import paths, and
repository scaffolding are healthy from day zero before domain logic is added.

Ref: Docs/implementation_plan.md, section 7, WP-00.
"""

from __future__ import annotations

import importlib
import logging
from pathlib import Path

import pandas as pd
import pytest

import src


@pytest.mark.fast
def test_package_version_and_null_handler() -> None:
    """The root ``src`` package exposes its version and attaches a ``NullHandler``."""
    assert src.__version__ == "0.1.0"
    package_logger = logging.getLogger("src")
    assert any(isinstance(handler, logging.NullHandler) for handler in package_logger.handlers)


@pytest.mark.fast
@pytest.mark.parametrize(
    "module_name",
    [
        "src.core",
        "src.ml",
        "src.training",
        "src.inference",
        "src.pipelines",
        "src.monitoring",
    ],
)
def test_subpackages_are_importable(module_name: str) -> None:
    """All planned subpackages are importable from repository root without editable install."""
    module = importlib.import_module(module_name)
    assert module.__name__ == module_name


@pytest.mark.fast
def test_repository_scaffolding_exists(repo_root: Path) -> None:
    """Required WP-00 scaffolding files are present and Python 3.12 is pinned."""
    required_files = [
        "pyproject.toml",
        ".python-version",
        ".gitignore",
        ".env.example",
        ".pre-commit-config.yaml",
        "Taskfile.yml",
        ".github/workflows/ci.yml",
        "Docs/implementation_plan.md",
        "README.md",
    ]
    for relative_path in required_files:
        assert (repo_root / relative_path).is_file(), f"Missing required WP-00 file: {relative_path}"

    pinned_python = (repo_root / ".python-version").read_text(encoding="utf-8").strip()
    assert pinned_python == "3.12", f"Expected .python-version to be 3.12, got {pinned_python!r}"


@pytest.mark.fast
@pytest.mark.parametrize(
    "dependency",
    [
        "boto3",
        "evidently",
        "fastapi",
        "joblib",
        "mlflow",
        "numpy",
        "pandas",
        "pydantic",
        "pydantic_settings",
        "sklearn",
        "uvicorn",
        "xgboost",
    ],
)
def test_core_runtime_dependencies_importable(dependency: str) -> None:
    """Key runtime dependencies declared in pyproject.toml are installed and importable."""
    module = importlib.import_module(dependency)
    assert module is not None


@pytest.mark.fast
def test_sample_binary_fixture_shape(sample_binary_df: pd.DataFrame) -> None:
    """Shared synthetic DataFrame fixture provides balanced binary labels offline."""
    assert len(sample_binary_df) == 6
    assert set(sample_binary_df["target"].tolist()) == {0, 1}
