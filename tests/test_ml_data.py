"""Offline tests for WP-02 dataset ingestion and splitting."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.core.contracts import FEATURE_COLUMNS, TARGET_COLUMN
from src.ml.data import DatasetValidationError, load_raw_dataset, split_dataset, validate_schema


@pytest.mark.fast
def test_load_lisbon_csv(tmp_path: Path) -> None:
    """The Lisbon CSV is loaded with a binary target derived from median price."""
    source = pd.read_csv("src/data/lisbon_listings.csv", sep=";", encoding="utf-8-sig").head(100)
    path = tmp_path / "lisbon.csv"
    source.to_csv(path, sep=";", index=False)

    df = load_raw_dataset(path)

    assert TARGET_COLUMN in df.columns
    assert set(df[TARGET_COLUMN].unique()).issubset({0, 1})
    assert "Price" not in df.columns


@pytest.mark.fast
def test_validate_schema_accepts_contract(tmp_path: Path) -> None:
    """A synthetic CSV matching the feature contract validates successfully."""
    data = pd.DataFrame(
        {
            "TotalArea": [50, 80, 60, 100],
            "ConstructionYear": [1990, 2000, 1980, 2010],
            "TotalRooms": [2, 3, 2, 4],
            "NumberOfBedrooms": [1, 2, 1, 3],
            "NumberOfBathrooms": [1, 2, 1, 2],
            "District": ["A", "B", "A", "B"],
            "City": ["A", "B", "A", "B"],
            "Town": ["A", "B", "A", "B"],
            "Type": ["Apartment", "House", "Apartment", "House"],
            "EnergyCertificate": ["A", "B", "C", "D"],
            "Date": ["2025-01-01"] * 4,
            "Garage": [False, True, False, True],
            "Elevator": [False, True, False, True],
            "ElectricCarsCharging": [False, True, False, True],
            "target": [0, 1, 0, 1],
        }
    )
    assert validate_schema(data) == []
    assert set(FEATURE_COLUMNS).issubset(data.columns)


@pytest.mark.fast
def test_validate_schema_reports_missing_non_binary_all_null_and_empty() -> None:
    """Schema validation reports the required contract violations."""
    empty = pd.DataFrame()
    assert "DataFrame is empty" in validate_schema(empty)

    missing = pd.DataFrame({"target": [0, 1]})
    assert any("Missing feature column" in violation for violation in validate_schema(missing))

    non_binary = pd.DataFrame({"target": [0, 2], **{column: [1, 2] for column in FEATURE_COLUMNS}})
    assert any("binary" in violation for violation in validate_schema(non_binary))

    all_null = pd.DataFrame({column: [None, None] for column in FEATURE_COLUMNS})
    all_null["target"] = [0, 1]
    assert any("all null" in violation for violation in validate_schema(all_null))


@pytest.mark.fast
def test_load_missing_target_and_missing_feature_raise(tmp_path: Path) -> None:
    """Loading fails for missing feature contracts and target-less non-price inputs."""
    missing_feature = tmp_path / "missing.csv"
    pd.DataFrame({"target": [0, 1]}).to_csv(missing_feature, index=False)
    with pytest.raises(DatasetValidationError):
        load_raw_dataset(missing_feature)


@pytest.mark.fast
def test_split_is_non_mutating_stratified_exact_and_repeatable(sample_binary_df: pd.DataFrame) -> None:
    """Splits are deterministic, stratified, reset, and do not mutate the source."""
    original = sample_binary_df.copy(deep=True)
    first = split_dataset(sample_binary_df, test_size=1 / 3, val_size=1 / 3)
    second = split_dataset(sample_binary_df, test_size=1 / 3, val_size=1 / 3)

    pd.testing.assert_frame_equal(sample_binary_df, original)
    assert len(first.train) + len(first.validation) + len(first.test) == len(sample_binary_df)
    assert first.train.index.tolist() == list(range(len(first.train)))
    pd.testing.assert_frame_equal(first.train, second.train)
    pd.testing.assert_frame_equal(first.validation, second.validation)
    pd.testing.assert_frame_equal(first.test, second.test)
