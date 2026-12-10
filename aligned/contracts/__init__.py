"""
Contracts declared with pydantic or SQLModel classes.

```python
from typing import Annotated
from pydantic import BaseModel, Field
from aligned.contracts import table, model, col, EntityKey, EventTimestamp, Regression

@table(source=FileSource.parquet_at("trips.parquet"))
class Trip(BaseModel):
    id: Annotated[int, EntityKey()]
    distance_km: Annotated[float, Field(ge=0, le=500)]
    duration_s: float | None = None
    ended_at: Annotated[datetime, EventTimestamp()]

@model(inputs=[col(Trip).distance_km])
class EtaPrediction(BaseModel):
    trip_id: Annotated[int, EntityKey(), References(col(Trip).id)]
    duration_s: Annotated[float, Regression(col(Trip).duration_s)]
```
"""

from aligned.contracts.check import ContractIssue, assert_valid, check
from aligned.contracts.col import ColumnRef, col
from aligned.contracts.compile import ProvenanceTags
from aligned.contracts.decorators import ContractMeta, aligned_meta, model, table
from aligned.contracts.metrics import (
    Metric,
    MetricNotApplicable,
    TargetData,
    metric,
)
from aligned.contracts.markers import (
    Actor,
    Classification,
    Corrections,
    Cost,
    CreatedBy,
    Dtype,
    EntityKey,
    EventTimestamp,
    Float32,
    Float64,
    Indexed,
    Int8,
    Int16,
    Int32,
    Int64,
    Latency,
    Marker,
    ModelVersion,
    PredictedAt,
    ProbabilityOf,
    RecItem,
    RecRank,
    RecScore,
    References,
    Regression,
    Shown,
    UInt8,
    UInt16,
    UInt32,
    UInt64,
    UpdatedAt,
    Vector,
    VerifiedAt,
    VerifiedBy,
)
from aligned.contracts.usage import record_cost
from aligned.contracts.store import (
    ContractModelStore,
    Evaluation,
    PredictionResult,
    TableStore,
    TrainingData,
    TypedJob,
    predict,
)

__all__ = [
    "Actor",
    "Classification",
    "Corrections",
    "Cost",
    "ColumnRef",
    "ContractIssue",
    "ContractMeta",
    "ContractModelStore",
    "CreatedBy",
    "Dtype",
    "EntityKey",
    "Evaluation",
    "EventTimestamp",
    "Float32",
    "Float64",
    "Indexed",
    "Int8",
    "Int16",
    "Int32",
    "Int64",
    "Latency",
    "Marker",
    "Metric",
    "MetricNotApplicable",
    "ModelVersion",
    "PredictedAt",
    "PredictionResult",
    "ProbabilityOf",
    "ProvenanceTags",
    "RecItem",
    "RecRank",
    "RecScore",
    "References",
    "Regression",
    "Shown",
    "TableStore",
    "TargetData",
    "TrainingData",
    "TypedJob",
    "UInt8",
    "UInt16",
    "UInt32",
    "UInt64",
    "UpdatedAt",
    "Vector",
    "VerifiedAt",
    "VerifiedBy",
    "aligned_meta",
    "assert_valid",
    "check",
    "col",
    "metric",
    "model",
    "predict",
    "record_cost",
    "table",
]
