from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta
from typing import TYPE_CHECKING, Any, Callable, Literal, Mapping, Sequence, TypeVar

from aligned.contracts import markers as m
from aligned.contracts.introspect import FieldSpec, fields_of
from aligned.schemas.feature import FeatureLocation

if TYPE_CHECKING:
    from aligned.compiler.model import ModelContractWrapper
    from aligned.data_source.batch_data_source import BatchDataSource
    from aligned.exposed_model.interface import ExposedModel
    from aligned.feature_view.feature_view import FeatureViewWrapper

T = TypeVar("T")

ALIGNED_ATTRIBUTE = "__aligned__"

# A function that takes a polars DataFrame with the input features, and returns predictions.
PredictFunction = Callable[[Any], Any]


@dataclass
class ContractMeta:
    kind: Literal["table", "model"]
    contract: type
    name: str
    description: str | None = None
    source: Any = None
    online: Any = None
    contacts: list[str] | None = None
    tags: list[str] | None = None
    acceptable_freshness: timedelta | None = None
    unacceptable_freshness: timedelta | None = None

    # Model only
    inputs: Mapping[str, Sequence[Any]] = field(default_factory=dict)
    default_inputs: str | None = None
    default_model: ExposedModel | PredictFunction | None = None
    default_version: str | None = None
    metrics: Any = None
    "Custom metrics computed in every evaluation"

    _wrapper: Any = field(default=None, repr=False)
    _fields: list[FieldSpec] | None = field(default=None, repr=False)

    @property
    def location(self) -> FeatureLocation:
        if self.kind == "table":
            return FeatureLocation.feature_view(self.name)
        return FeatureLocation.model(self.name)

    @property
    def fields(self) -> list[FieldSpec]:
        if self._fields is None:
            self._fields = fields_of(self.contract)
        return self._fields

    def field(self, name: str) -> FieldSpec:
        for spec in self.fields:
            if spec.name == name:
                return spec
        raise KeyError(f"'{self.contract.__name__}' has no field named '{name}'")

    @property
    def entity_fields(self) -> list[FieldSpec]:
        """
        Fields marked with `EntityKey()`, or the primary keys when no field is marked.
        """
        marked = [
            spec
            for spec in self.fields
            if spec.has(m.EntityKey) or _is_entity_factory(spec)
        ]
        if marked:
            return marked
        return [spec for spec in self.fields if spec.primary_key]

    @property
    def event_timestamp_field(self) -> FieldSpec | None:
        found = [
            spec
            for spec in self.fields
            if spec.has(m.EventTimestamp) or _is_event_factory(spec)
        ]
        if len(found) > 1:
            raise ValueError(
                f"'{self.contract.__name__}' has more than one event timestamp: {[f.name for f in found]}"
            )
        return found[0] if found else None

    def fields_with(self, marker_type: type) -> list[FieldSpec]:
        return [spec for spec in self.fields if spec.has(marker_type)]

    def wrapper(self) -> FeatureViewWrapper | ModelContractWrapper:
        "The existing aligned contract that this class compiles into."
        if self._wrapper is None:
            from aligned.contracts.compile import (
                build_model_wrapper,
                build_view_wrapper,
            )

            if self.kind == "table":
                self._wrapper = build_view_wrapper(self)
            else:
                self._wrapper = build_model_wrapper(self)
        return self._wrapper


def _is_entity_factory(spec: FieldSpec) -> bool:
    from aligned.compiler.feature_factory import FeatureFactory
    from aligned.schemas.feature import StaticFeatureTags

    for marker in spec.markers:
        if isinstance(marker, FeatureFactory) and StaticFeatureTags.is_entity in (
            marker.tags or set()
        ):
            return True
    return False


def _is_event_factory(spec: FieldSpec) -> bool:
    from aligned.compiler.feature_factory import EventTimestamp

    return any(isinstance(marker, EventTimestamp) for marker in spec.markers)


def aligned_meta(contract: Any) -> ContractMeta | None:
    "The aligned metadata of a decorated contract class, if any."
    if not isinstance(contract, type):
        return None
    meta = contract.__dict__.get(ALIGNED_ATTRIBUTE)
    if isinstance(meta, ContractMeta):
        return meta
    return None


def require_meta(contract: Any) -> ContractMeta:
    meta = aligned_meta(contract)
    if meta is None:
        name = getattr(contract, "__name__", repr(contract))
        raise ValueError(
            f"'{name}' is not an aligned contract. "
            "Decorate it with @aligned.contracts.table(...) or @aligned.contracts.model(...)."
        )
    return meta


def _default_name(contract: type) -> str:
    from aligned.sources.renamer import camel_to_snake_case

    table_name = (
        getattr(contract, "__tablename__", None)
        if "__table__" in contract.__dict__
        else None
    )
    if isinstance(table_name, str):
        return table_name
    return camel_to_snake_case(contract.__name__)


def _attach(contract: type, meta: ContractMeta) -> None:
    type.__setattr__(contract, ALIGNED_ATTRIBUTE, meta)


def table(
    source: BatchDataSource | Any | None = None,
    *,
    name: str | None = None,
    description: str | None = None,
    online: BatchDataSource | None = None,
    contacts: list[str] | None = None,
    tags: list[str] | None = None,
    acceptable_freshness: timedelta | None = None,
    unacceptable_freshness: timedelta | None = None,
) -> Callable[[type[T]], type[T]]:
    """
    Turns a pydantic or SQLModel class into an aligned table contract.

    The class is returned unchanged, so it can still be used in FastAPI, SQLAlchemy, etc.

    ```python
    @table(source=FileSource.parquet_at("trips.parquet"))
    class Trip(BaseModel):
        id: Annotated[int, EntityKey()]
        distance_km: Annotated[float, Field(ge=0, description="Haversine distance")]
        ended_at: Annotated[datetime, EventTimestamp()]
    ```

    Args:
        source: Where the data is stored. Defaults to an in memory source.
        name: The contract name. Defaults to the SQL table name, or the class name in snake case.
        online: A low latency source used to fetch features when predicting.
    """

    def decorator(contract: type[T]) -> type[T]:
        _attach(
            contract,
            ContractMeta(
                kind="table",
                contract=contract,
                name=name or _default_name(contract),
                description=description or contract.__dict__.get("__doc__"),
                source=source,
                online=online,
                contacts=contacts,
                tags=tags,
                acceptable_freshness=acceptable_freshness,
                unacceptable_freshness=unacceptable_freshness,
            ),
        )
        return contract

    return decorator


def model(
    inputs: Sequence[Any] | Mapping[str, Sequence[Any]],
    *,
    name: str | None = None,
    default_inputs: str | None = None,
    description: str | None = None,
    output_source: BatchDataSource | Any | None = None,
    online: BatchDataSource | None = None,
    default_model: ExposedModel | PredictFunction | None = None,
    default_version: str | None = None,
    metrics: Sequence[Any] | Mapping[str, Callable[[Any], Any]] | None = None,
    contacts: list[str] | None = None,
    tags: list[str] | None = None,
    acceptable_freshness: timedelta | None = None,
    unacceptable_freshness: timedelta | None = None,
) -> Callable[[type[T]], type[T]]:
    """
    Turns a pydantic class into a model contract, where the class describes the model output.

    ```python
    @model(
        inputs={
            "v1": [col(Trip).distance_km, col(Trip).hour],
            "v2": [col(Trip).distance_km, col(Trip).hour, col(Trip).passengers],
        },
        default_inputs="v2",
        default_model=my_predict_function,
    )
    class EtaPrediction(BaseModel):
        trip_id: Annotated[int, EntityKey(), References(col(Trip).id)]
        duration_s: Annotated[float, Regression(col(Trip).duration_s)]
        model_version: Annotated[str, ModelVersion()]
        predicted_at: Annotated[datetime, PredictedAt()]
    ```

    Args:
        inputs: The input features, as `col(...)` references or whole tables.
            Use a dict to define named input versions.
        default_inputs: The input version to use by default.
        output_source: Where predictions are stored.
        online: A low latency source to store and serve predictions from.
        default_model: The model to run when no other model is given.
            Either an aligned `ExposedModel` or a function from a polars DataFrame to predictions.
        default_version: The model version to write when running `default_model`.
        metrics: Custom metrics computed in every evaluation, see `aligned.contracts.metric`.
    """

    if isinstance(inputs, Mapping):
        input_versions = {key: list(value) for key, value in inputs.items()}
        if not input_versions:
            raise ValueError("Expected at least one input version")
        used_default = default_inputs or next(iter(input_versions.keys()))
    else:
        used_default = default_inputs or "default"
        input_versions = {used_default: list(inputs)}

    if used_default not in input_versions:
        raise ValueError(
            f"default_inputs '{used_default}' is not one of the input versions {list(input_versions)}"
        )

    def decorator(contract: type[T]) -> type[T]:
        _attach(
            contract,
            ContractMeta(
                kind="model",
                contract=contract,
                name=name or _default_name(contract),
                description=description or contract.__dict__.get("__doc__"),
                source=output_source,
                online=online,
                contacts=contacts,
                tags=tags,
                acceptable_freshness=acceptable_freshness,
                unacceptable_freshness=unacceptable_freshness,
                inputs=input_versions,
                default_inputs=used_default,
                default_model=default_model,
                default_version=default_version,
                metrics=metrics,
            ),
        )
        return contract

    return decorator
