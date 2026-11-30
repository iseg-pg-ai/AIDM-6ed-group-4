"""Shared pytest fixtures for AIDM Group 4.

Every fixture defined here is 100% offline, deterministic, and side-effect free:
temporary files are written strictly to pytest's ``tmp_path``.

Ref: Docs/implementation_plan.md, section 7, WP-00.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture
def repo_root() -> Path:
    """Return the absolute path of the repository root containing ``pyproject.toml``."""
    return Path(__file__).resolve().parents[1]


@pytest.fixture
def sample_binary_df() -> pd.DataFrame:
    """Return a small, deterministic tabular binary classification DataFrame."""
    return pd.DataFrame(
        {
            "num_feature_a": [10.0, 20.0, 30.0, 40.0, 15.0, 35.0],
            "num_feature_b": [1.5, 2.5, 3.5, 4.5, 2.0, 4.0],
            "cat_feature": ["A", "B", "A", "B", "A", "B"],
            "target": [0, 1, 0, 1, 0, 1],
        }
    )
