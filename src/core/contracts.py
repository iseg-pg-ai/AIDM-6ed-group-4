"""Shared data and model contracts for the MLOps pipeline.

Ref: Docs/implementation_plan.md, section 3.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

TARGET_COLUMN: str = "target"
NUMERIC_FEATURES: tuple[str, ...] = (
    "TotalArea",
    "ConstructionYear",
    "TotalRooms",
    "NumberOfBedrooms",
    "NumberOfBathrooms",
)
CATEGORICAL_FEATURES: tuple[str, ...] = (
    "District",
    "City",
    "Town",
    "Type",
    "EnergyCertificate",
    "Date",
    "Garage",
    "Elevator",
    "ElectricCarsCharging",
)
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
