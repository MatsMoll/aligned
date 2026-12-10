"""
Markers that can be added to `typing.Annotated` fields in a pydantic or SQLModel class.

```python
class Trip(BaseModel):
    id: Annotated[int, EntityKey()]
    ended_at: Annotated[datetime, EventTimestamp()]
```

Markers only describe what a field *means*. Validation rules like bounds, lengths, patterns and
descriptions are read from pydantic's own `Field(...)`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any, Generic, Literal, Sequence, TypeVar

T = TypeVar("T")


class Marker:
    "Base class for every aligned field marker."


# ---------------------------------------------------------------------------
# Structural markers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EntityKey(Marker):
    """
    Marks a field as (part of) the entity key of a table or model output.

    When any field in a class has an `EntityKey` marker, those fields are the entity keys,
    and SQL primary keys are ignored. Otherwise all `primary_key=True` fields are used.
    """


@dataclass(frozen=True)
class EventTimestamp(Marker):
    """
    The time the row describes. Used for point-in-time correct joins and freshness.

    Args:
        ttl: How long a value is valid after the event timestamp.
    """

    ttl: timedelta | None = None


@dataclass(frozen=True)
class PredictedAt(EventTimestamp):
    "The time a prediction was made. Filled in automatically when running a model."


@dataclass(frozen=True)
class UpdatedAt(Marker):
    "When the row was last updated. Used to compute freshness when no event timestamp exists."


@dataclass(frozen=True)
class References(Marker, Generic[T]):
    """
    Declares that a field references a column in another contract, e.g. a foreign key.

    Joins between contracts use matching names, or a `References` marker when the names differ.

    ```python
    trip_id: Annotated[int, EntityKey(), References(col(Trip).id)]
    ```
    """

    column: T


@dataclass(frozen=True)
class ModelVersion(Marker):
    "The version of the model that produced a prediction. Filled in automatically when running a model."


# ---------------------------------------------------------------------------
# Prediction targets
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Regression(Marker, Generic[T]):
    """
    The field is a regression prediction of `target`, which is the ground truth.

    ```python
    duration_s: Annotated[float, Regression(col(Trip).duration_s)]
    ```
    """

    target: T


@dataclass(frozen=True)
class Classification(Marker, Generic[T]):
    """
    The field is a class prediction of `target`, which is the ground truth.

    ```python
    is_fraud: Annotated[bool, Classification(col(FraudLabel).is_fraud)]
    ```
    """

    target: T


@dataclass(frozen=True)
class ProbabilityOf(Marker, Generic[T]):
    """
    The field is the predicted probability that `target == value`.

    The output must also contain a `Classification` field for the same target.

    ```python
    p_fraud: Annotated[float, ProbabilityOf(col(FraudLabel).is_fraud, True)]
    ```
    """

    target: T
    value: T


@dataclass(frozen=True)
class RecItem(Marker, Generic[T]):
    """
    The item being recommended, in a long format (one row per user and item) recommendation output.
    """

    item: T


@dataclass(frozen=True)
class RecScore(Marker):
    """
    A recommendation score, where higher is more relevant.

    Args:
        relevance: The ground truth relevance, e.g. `col(Click).clicked`.
        top_k: The number of items that is expected to be evaluated per entity.
    """

    relevance: Any = None
    top_k: int = 10


@dataclass(frozen=True)
class RecRank(Marker):
    """
    A recommendation rank, where 1 is the most relevant.
    """

    relevance: Any = None
    top_k: int = 10


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Corrections(Marker):
    """
    The target's ground truths are corrections of the shown predictions.

    The ground truth table only contains a row when a user changed (or re-selected) the
    suggestion. A shown prediction without a correction counts as accepted, and therefore
    correct, once `accept_after` has passed. Until then it is pending.

    ```python
    class TicketCategory(BaseModel):
        category: Annotated[
            str,
            Classification(col(CategoryChange).category),
            Corrections(accept_after=timedelta(hours=24)),
        ]
    ```

    Every shown prediction gets a `label_state`:

    - `corrected`: a correction changed the prediction
    - `confirmed`: a correction with the same value as the prediction
    - `accepted`: no correction within `accept_after`
    - `pending`: no correction yet, and `accept_after` has not passed
    """

    accept_after: timedelta = timedelta(0)


@dataclass(frozen=True)
class Shown(Marker):
    """
    A boolean output field that is true when the prediction was shown to the user,
    and could therefore be corrected. Needed when multiple model versions predict the
    same entities, e.g. with shadow models, as only the shown predictions are accepted
    by default. Without it, every prediction is assumed to be shown.
    """


@dataclass(frozen=True)
class Latency(Marker):
    """
    How long the prediction took. Filled automatically by `predict`, unless the model
    returns the column itself.

    For a batch, every row gets the duration of the whole call.

    Args:
        unit: `ms` or `s`.
        scope: `model` only times the model call, while `total` also includes loading
            the input features.
    """

    unit: Literal["ms", "s"] = "ms"
    scope: Literal["model", "total"] = "model"


@dataclass(frozen=True)
class Cost(Marker):
    """
    What the prediction cost. Filled automatically by `predict`, unless the model returns
    the column itself, as `per_row + (per_call + recorded) / rows`, where `recorded` is what
    the model reported with `record_cost(...)` during the call.

    When no price is set and nothing is recorded, the cost is unknown and left empty,
    so the field should then be optional.

    ```python
    cost_usd: Annotated[float | None, Cost()]                      # reported by the model
    cost_usd: Annotated[float, Cost(per_row=0.0004)]               # a fixed price
    ```
    """

    per_row: float = 0.0
    per_call: float = 0.0
    currency: str = "USD"


@dataclass(frozen=True)
class CreatedBy(Marker):
    """
    Who created the row, e.g. who labeled a ground truth.

    Actors are written as `kind:name`, e.g. `human:mats` or `bot:llm-judge@v2`.
    """


@dataclass(frozen=True)
class VerifiedBy(Marker):
    """
    Who verified the row, written as `kind:name`. A null value means that the row is not verified.
    """


@dataclass(frozen=True)
class VerifiedAt(Marker):
    "When the row was verified."


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Dtype(Marker):
    """
    An explicit data type, which wins over the inferred one.

    Any aligned feature factory can also be used as a marker, e.g. `Annotated[float, aligned.Float32()]`.
    """

    name: str


@dataclass(frozen=True)
class Int8(Dtype):
    name: str = "int8"


@dataclass(frozen=True)
class Int16(Dtype):
    name: str = "int16"


@dataclass(frozen=True)
class Int32(Dtype):
    name: str = "int32"


@dataclass(frozen=True)
class Int64(Dtype):
    name: str = "int64"


@dataclass(frozen=True)
class UInt8(Dtype):
    name: str = "uint8"


@dataclass(frozen=True)
class UInt16(Dtype):
    name: str = "uint16"


@dataclass(frozen=True)
class UInt32(Dtype):
    name: str = "uint32"


@dataclass(frozen=True)
class UInt64(Dtype):
    name: str = "uint64"


@dataclass(frozen=True)
class Float32(Dtype):
    name: str = "float32"


@dataclass(frozen=True)
class Float64(Dtype):
    name: str = "float64"


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Vector(Marker):
    """
    The field is an embedding vector with a fixed size, e.g. `list[float]`.
    Compiles to aligned's `embedding-<size>` type.

    ```python
    class Document(BaseModel):
        id: Annotated[int, EntityKey()]
        title: str
        vector: Annotated[list[float], Vector(384)]
    ```
    """

    size: int


@dataclass(frozen=True)
class Indexed(Marker):
    """
    Stores a `Vector` field in a vector index, so it can be searched.
    Only supported on tables, not on model outputs.

    ```python
    @table(source=...)
    class Document(BaseModel):
        id: Annotated[int, EntityKey()]
        title: str
        vector: Annotated[
            list[float],
            Vector(384),
            Indexed(RedisConfig.from_env().vector_index("docs"), metadata=["title"]),
        ]
    ```

    Args:
        storage: The aligned `VectorStorage` that holds the index.
        metadata: Columns in the same table that are stored with the vector, given as field names.
            `col(Table).column` also works, but not inside the class that is being defined.
    """

    storage: Any
    metadata: Sequence[Any] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", tuple(self.metadata))


@dataclass(frozen=True)
class Actor:
    """
    A parsed `kind:name` actor string.

    ```python
    Actor.parse("bot:llm-judge@v2")  # Actor(kind="bot", name="llm-judge@v2")
    ```
    """

    kind: str
    name: str = field(default="")

    @staticmethod
    def parse(value: str) -> Actor:
        if ":" not in value:
            return Actor(kind="unknown", name=value)
        kind, name = value.split(":", 1)
        return Actor(kind=kind, name=name)

    @staticmethod
    def human(name: str) -> str:
        return f"human:{name}"

    @staticmethod
    def bot(name: str) -> str:
        return f"bot:{name}"

    def __str__(self) -> str:
        return f"{self.kind}:{self.name}"
