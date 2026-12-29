"""Dataset ingestion, schema validation, and deterministic splitting.

Ref: Docs/implementation_plan.md, section 6, WP-02.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import cast

import pandas as pd
from sklearn.model_selection import train_test_split

from src.core.contracts import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    DatasetSplits,
)

LOGGER = logging.getLogger(__name__)


class DatasetValidationError(ValueError):
    """Raised when an input DataFrame violates the expected feature or target contract."""


def validate_schema(df: pd.DataFrame, *, require_target: bool = True) -> list[str]:
    """Return schema violations for a DataFrame.

    Args:
        df: DataFrame to validate.
        require_target: Whether the binary target column must be present.

    Returns:
        A list of violation descriptions. An empty list means valid.
    """
    violations: list[str] = []
    if df.empty:
        violations.append("DataFrame is empty")

    missing_features = [column for column in FEATURE_COLUMNS if column not in df.columns]
    violations.extend(f"Missing feature column: {column}" for column in missing_features)

    for column in FEATURE_COLUMNS:
        if column in df.columns and int(cast(pd.Series, df[column]).notna().sum()) == 0:
            violations.append(f"Feature column is all null: {column}")

    if require_target:
        if TARGET_COLUMN not in df.columns:
            violations.append(f"Missing target column: {TARGET_COLUMN}")
        else:
            target = cast(pd.Series, df[TARGET_COLUMN])
            if bool(target.isna().any()):
                violations.append("Target column contains null values")
            else:
                numeric = cast(pd.Series, pd.to_numeric(target, errors="coerce"))
                integer_values = all(float(value).is_integer() for value in numeric.dropna())
                if not integer_values or set(numeric.dropna().unique()) - {0, 1}:
                    violations.append("Target column must contain only binary integer values 0 and 1")

    return violations


def _encode_target(series: pd.Series) -> pd.Series:
    """Encode a target series as integer 0/1 when it is numeric or string-coded."""
    numeric = cast(pd.Series, pd.to_numeric(series, errors="coerce"))
    if set(numeric.dropna().unique()).issubset({0, 1}):
        return numeric.fillna(-1).astype("int64")

    normalized = series.astype("string").str.strip().str.lower()
    positive = {"1", "true", "yes", "y", "positive", "satisfied", "expensive"}
    negative = {"0", "false", "no", "n", "negative", "dissatisfied", "cheap"}
    if normalized.isin(positive | negative).all():
        return normalized.isin(positive).astype("int64")
    raise DatasetValidationError("Target column must contain only binary integer values 0 and 1")


def load_raw_dataset(path: Path) -> pd.DataFrame:
    """Load a raw CSV and prepare it for schema validation.

    Args:
        path: Path to the source CSV.

    Returns:
        A copied, feature-only DataFrame with an integer target column.

    Raises:
        DatasetValidationError: If the file is empty or violates the data contract.
    """
    raw = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
    if raw.empty:
        raise DatasetValidationError("DataFrame is empty")

    df = raw.copy()
    if TARGET_COLUMN not in df.columns:
        if "Price" not in df.columns:
            violations = validate_schema(df)
            raise DatasetValidationError("; ".join(violations))
        prices = cast(pd.Series, pd.to_numeric(df["Price"], errors="coerce"))
        median_price = cast(float, prices.median())
        df[TARGET_COLUMN] = (prices >= median_price).astype("int64")
        df = df.drop(columns=["Price"])

    df[TARGET_COLUMN] = _encode_target(cast(pd.Series, df[TARGET_COLUMN]))

    identifier_columns = [
        column for column in df.columns if column.lower() in {"id", "index", "listing_id", "record_id"}
    ]
    df = df.drop(columns=identifier_columns)

    violations = validate_schema(df)
    if violations:
        LOGGER.error("Dataset schema validation failed: %s", "; ".join(violations))
        raise DatasetValidationError("; ".join(violations))
    return df


def split_dataset(
    df: pd.DataFrame,
    *,
    test_size: float = 0.2,
    val_size: float = 0.2,
    random_state: int = 42,
) -> DatasetSplits:
    """Perform a deterministic stratified train/validation/test split.

    Args:
        df: Validated DataFrame to split.
        test_size: Fraction assigned to the test split.
        val_size: Fraction assigned to the validation split.
        random_state: Seed used for reproducibility.

    Returns:
        Dataset splits with indexes reset and contract metadata.

    Raises:
        DatasetValidationError: If split fractions or class counts are invalid.
    """
    if not 0.0 < test_size < 1.0 or not 0.0 < val_size < 1.0:
        raise DatasetValidationError("test_size and val_size must be between 0 and 1")
    if test_size + val_size >= 1.0:
        raise DatasetValidationError("test_size and val_size must sum to less than 1")

    if df.empty:
        raise DatasetValidationError("DataFrame is empty")
    if TARGET_COLUMN not in df.columns:
        raise DatasetValidationError(f"Missing target column: {TARGET_COLUMN}")
    target_violations = validate_schema(df, require_target=True)
    target_violations = [
        violation
        for violation in target_violations
        if violation.startswith("Target") or violation.startswith("Missing target")
    ]
    if target_violations:
        raise DatasetValidationError("; ".join(target_violations))

    source = df.copy(deep=True)
    target = cast(pd.Series, source[TARGET_COLUMN])
    remaining_size = 1.0 - test_size
    adjusted_val_size = val_size / remaining_size

    split_once = train_test_split(
        source,
        test_size=test_size,
        random_state=random_state,
        stratify=target,
    )
    train_and_validation = cast(pd.DataFrame, split_once[0])
    test = cast(pd.DataFrame, split_once[1])
    split_twice = train_test_split(
        train_and_validation,
        test_size=adjusted_val_size,
        random_state=random_state,
        stratify=cast(pd.Series, train_and_validation[TARGET_COLUMN]),
    )
    train = cast(pd.DataFrame, split_twice[0])
    validation = cast(pd.DataFrame, split_twice[1])

    train = train.reset_index(drop=True)
    validation = validation.reset_index(drop=True)
    test = test.reset_index(drop=True)
    return DatasetSplits(
        train=train,
        validation=validation,
        test=test,
        feature_columns=FEATURE_COLUMNS,
        target_column=TARGET_COLUMN,
    )
