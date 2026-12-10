"""
Typed store APIs for contracts declared with `aligned.contracts`.

```python
store = ContractStore.with_contracts(Trip, EtaPrediction)

trips: list[Trip] = await store.table(Trip).all().to_models()
pred: EtaPrediction = await store.model(EtaPrediction).predict_one({"trip_id": 1, "distance_km": 4.2})
```
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from types import EllipsisType
from typing import (
    TYPE_CHECKING,
    Any,
    Awaitable,
    Callable,
    Generic,
    Iterable,
    Literal,
    Mapping,
    Sequence,
    TypeVar,
    Union,
    overload,
)

import polars as pl

from aligned.contracts import markers as m
from aligned.contracts.col import ColumnRef, as_column_ref
from aligned.contracts.compile import input_references
from aligned.contracts.decorators import ContractMeta, aligned_meta, require_meta
from aligned.contracts.metrics import (
    Metric,
    MetricFunction,
    TargetData,
    as_metrics,
)
from aligned.schemas.feature import FeatureLocation

if TYPE_CHECKING:
    from aligned.exposed_model.interface import ExposedModel
    from aligned.feature_store import ContractStore, FeatureViewStore
    from aligned.model_store import ModelFeatureStore
    from aligned.retrieval_job import RetrievalJob, SupervisedJob

T = TypeVar("T")

# A column name, a column in another contract, or an aliased polars expression.
# Signatures accept `Any`, as `col(Contract).column` is typed as the column's value type.
GroupKey = Union[str, ColumnRef[Any], pl.Expr]

Rows = pl.DataFrame | dict[str, list[Any]] | Sequence[dict[str, Any]] | Sequence[Any]


def _to_polars(values: Any) -> pl.DataFrame:
    from pydantic import BaseModel

    if isinstance(values, pl.DataFrame):
        return values
    if isinstance(values, pl.LazyFrame):
        return values.collect()
    if isinstance(values, BaseModel):
        return pl.DataFrame([values.model_dump()])
    if isinstance(values, dict):
        if values and all(isinstance(value, list) for value in values.values()):
            return pl.DataFrame(values)
        return pl.DataFrame([values])
    if isinstance(values, Iterable):
        rows = [
            row.model_dump() if isinstance(row, BaseModel) else dict(row)
            for row in values
        ]
        return pl.DataFrame(rows)

    try:
        import pandas as pd

        if isinstance(values, pd.DataFrame):
            return pl.from_pandas(values)
    except ImportError:
        pass
    raise TypeError(f"Unable to convert {type(values)} to a polars DataFrame")


def _models_from(contract: type[T], df: pl.DataFrame) -> list[T]:
    fields = set(contract.model_fields.keys())  # type: ignore
    columns = [column for column in df.columns if column in fields]
    return [contract.model_validate(row) for row in df.select(columns).to_dicts()]  # type: ignore


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


@dataclass
class TypedJob(Generic[T]):
    """
    A retrieval job that knows which contract the rows follow.

    Every method on `RetrievalJob` is also available.
    """

    contract: type[T]
    job: RetrievalJob

    async def to_polars(self) -> pl.DataFrame:
        return await self.job.to_polars()

    async def to_lazy_polars(self) -> pl.LazyFrame:
        return await self.job.to_lazy_polars()

    async def to_pandas(self) -> Any:
        return await self.job.to_pandas()

    async def to_models(self) -> list[T]:
        "Loads the rows as instances of the contract class."
        return _models_from(self.contract, await self.job.to_polars())

    async def to_dicts(self) -> list[dict[str, Any]]:
        return (await self.job.to_polars()).to_dicts()

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") or name in ("contract", "job"):
            raise AttributeError(name)
        return getattr(self.job, name)


@dataclass
class TableStore(Generic[T]):
    contract: type[T]
    view_store: FeatureViewStore

    @property
    def meta(self) -> ContractMeta:
        return require_meta(self.contract)

    def all(self, limit: int | None = None) -> TypedJob[T]:
        return TypedJob(self.contract, self.view_store.all(limit))

    def filter(self, filter: pl.Expr | str) -> TypedJob[T]:
        return TypedJob(self.contract, self.view_store.filter(filter))

    def between(self, start: datetime, end: datetime) -> TypedJob[T]:
        return TypedJob(self.contract, self.view_store.between_dates(start, end))

    def features_for(self, entities: Rows) -> TypedJob[T]:
        return TypedJob(
            self.contract, self.view_store.features_for(_to_polars(entities))
        )

    async def insert(self, rows: Rows | T) -> None:
        await self.view_store.store.insert_into(self.meta.location, _to_polars(rows))

    async def upsert(self, rows: Rows | T) -> None:
        await self.view_store.store.upsert_into(self.meta.location, _to_polars(rows))

    async def upsert_online(self, rows: Rows | T) -> None:
        store = self.view_store.store
        if self.meta.location not in store.online_sources:
            raise ValueError(f"'{self.contract.__name__}' has no online source.")
        await store.online().upsert_into(self.meta.location, _to_polars(rows))


# ---------------------------------------------------------------------------
# Joins between a model and its tables
# ---------------------------------------------------------------------------


def key_mapping(model_meta: ContractMeta) -> dict[FeatureLocation, dict[str, str]]:
    """
    How the entity keys of other contracts map to the entity keys of a model.

    Returns a dict of `location -> {other_key: model_key}`, based on `References` markers.
    """
    mapping: dict[FeatureLocation, dict[str, str]] = {}
    for spec in model_meta.entity_fields:
        reference = spec.marker(m.References)
        if reference is None:
            continue
        ref = as_column_ref(reference.column)
        mapping.setdefault(ref.location, {})[ref.column] = spec.name
    return mapping


def model_keys_for(model_meta: ContractMeta, other: ContractMeta) -> dict[str, str]:
    """
    The `{other_key: model_key}` mapping needed to join `other` onto the model's entity keys.
    """
    model_keys = {spec.name for spec in model_meta.entity_fields}
    references = key_mapping(model_meta).get(other.location, {})

    result: dict[str, str] = {}
    for spec in other.entity_fields:
        if spec.name in references:
            result[spec.name] = references[spec.name]
        elif spec.name in model_keys:
            result[spec.name] = spec.name
        else:
            raise ValueError(
                f"Unable to join '{other.contract.__name__}' onto '{model_meta.contract.__name__}'. "
                f"The key '{spec.name}' is not an entity key in the model. "
                f"Add `References(col({other.contract.__name__}).{spec.name})` to one of the model's entity keys."
            )
    return result


def target_fields(meta: ContractMeta) -> list[tuple[Any, ColumnRef[Any]]]:
    "(field spec, ground truth reference) for every prediction target in a model."
    targets = []
    for spec in meta.fields:
        marker = spec.marker(m.Regression) or spec.marker(m.Classification)
        if marker is not None:
            targets.append((spec, as_column_ref(marker.target)))
    return targets


def corrections_of(meta: ContractMeta) -> m.Corrections | None:
    "The `Corrections` marker of a model, when its ground truths are corrections."
    markers = [spec.require(m.Corrections) for spec in meta.fields_with(m.Corrections)]
    if not markers:
        return None
    return max(markers, key=lambda marker: marker.accept_after)


# ---------------------------------------------------------------------------
# Predictions
# ---------------------------------------------------------------------------


class PredictionResult(Generic[T]):
    """
    The output of running a model. Computed once and cached.

    ```python
    df = await store.model(Eta).predict(entities).to_polars()
    await store.model(Eta).predict(entities).upsert_online()
    ```
    """

    def __init__(
        self,
        model_store: ContractModelStore[T],
        compute: Callable[[], Awaitable[pl.DataFrame]],
    ):
        self._model_store = model_store
        self._compute = compute
        self._result: pl.DataFrame | None = None

    async def to_polars(self) -> pl.DataFrame:
        if self._result is None:
            self._result = await self._compute()
        return self._result

    async def to_pandas(self) -> Any:
        return (await self.to_polars()).to_pandas()

    async def to_models(self) -> list[T]:
        return _models_from(self._model_store.contract, await self.to_polars())

    async def to_dicts(self) -> list[dict[str, Any]]:
        return (await self.to_polars()).to_dicts()

    def _output_store(self) -> ContractStore:
        return self._model_store.base.store

    async def store(self) -> pl.DataFrame:
        "Inserts the predictions into the model's output source."
        df = await self.to_polars()
        await self._model_store._write(df, mode="insert")
        return df

    async def upsert(self) -> pl.DataFrame:
        "Upserts the predictions into the model's output source."
        df = await self.to_polars()
        await self._model_store._write(df, mode="upsert")
        return df

    async def upsert_online(self) -> pl.DataFrame:
        """
        Upserts the predictions into the model's online source, keeping the latest
        prediction per entity and model version. Suited for serving predictions in an application.
        """
        df = await self.to_polars()
        await self._model_store._write(df, mode="upsert", online=True)
        return df

    async def append_online(self) -> pl.DataFrame:
        """
        Appends the predictions to the model's online source, keeping every prediction.
        Suited for analytics and evaluation, as no history is lost.
        """
        df = await self.to_polars()
        await self._model_store._write(df, mode="insert", online=True)
        return df

    async def write_online(self, method: StoreMethod) -> pl.DataFrame:
        "Writes the predictions to the online source with either `upsert` or `append`."
        if method == "upsert":
            return await self.upsert_online()
        if method == "append":
            return await self.append_online()
        raise ValueError(
            f"Unknown store method '{method}'. Expected 'upsert' or 'append'."
        )


Predictor = Callable[[pl.DataFrame], Any]

# How predictions are written to the online source.
# - `upsert`: keep the latest prediction per entity and model version. Suited for applications.
# - `append`: keep every prediction. Suited for analytics and evaluation.
StoreMethod = Literal["upsert", "append"]


@dataclass
class ContractModelStore(Generic[T]):
    """
    A typed store for a model contract declared with `aligned.contracts.model`.

    The existing `ModelFeatureStore` is available as `.base`, and any method not defined here
    is forwarded to it.
    """

    contract: type[T]
    base: ModelFeatureStore

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") or name in ("contract", "base"):
            raise AttributeError(name)
        return getattr(self.base, name)

    @property
    def meta(self) -> ContractMeta:
        return require_meta(self.contract)

    @property
    def store(self) -> ContractStore:
        return self.base.store

    @property
    def entity_names(self) -> list[str]:
        return [spec.name for spec in self.meta.entity_fields]

    def input_refs(self, inputs: str | None = None) -> list[ColumnRef[Any]]:
        versions = input_references(self.meta)
        version = inputs or self.meta.default_inputs or next(iter(versions))
        if version not in versions:
            raise ValueError(
                f"Unknown input version '{version}'. Expected one of {list(versions)}"
            )
        return versions[version]

    def input_names(self, inputs: str | None = None) -> list[str]:
        names: list[str] = []
        for ref in self.input_refs(inputs):
            if ref.column not in names:
                names.append(ref.column)
        return names

    # -- Loading input features ----------------------------------------------

    def _with_table_keys(
        self, df: pl.DataFrame, refs: list[ColumnRef[Any]]
    ) -> tuple[pl.DataFrame, list[str]]:
        "Adds the entity keys of the input tables, based on the model keys. Returns the added columns."
        added: list[str] = []
        sources: dict[str, str] = {}
        for contract in {ref.contract for ref in refs}:
            other = require_meta(contract)
            for other_key, model_key in model_keys_for(self.meta, other).items():
                if other_key == model_key or other_key in df.columns:
                    continue
                if sources.get(other_key, model_key) != model_key:
                    raise ValueError(
                        f"The key '{other_key}' is used by multiple input tables with different meanings "
                        f"('{sources[other_key]}' and '{model_key}'). Rename one of the keys."
                    )
                if model_key not in df.columns:
                    raise ValueError(
                        f"Missing the entity key '{model_key}' needed to load '{contract.__name__}'."
                    )
                sources[other_key] = model_key
                df = df.with_columns(pl.col(model_key).alias(other_key))
                added.append(other_key)
        return df, added

    async def _load_inputs(
        self,
        entities: pl.DataFrame,
        inputs: str | None,
        event_timestamp_column: str | None = None,
        store: ContractStore | None = None,
    ) -> pl.DataFrame:
        return await self._load_columns(
            entities, self.input_refs(inputs), event_timestamp_column, store
        )

    async def _load_columns(
        self,
        entities: pl.DataFrame,
        refs: Sequence[ColumnRef[Any]],
        event_timestamp_column: str | None = None,
        store: ContractStore | None = None,
    ) -> pl.DataFrame:
        "Joins columns from other contracts onto rows keyed by the model's entity keys."
        missing = [
            ref
            for ref in refs
            if ref.column not in entities.columns and ref.contract is not self.contract
        ]
        if not missing:
            return entities

        used_store = store or self.store
        df, added = self._with_table_keys(entities, missing)
        loaded = await used_store.features_for(
            df,
            [ref.feature_reference() for ref in missing],
            event_timestamp_column=event_timestamp_column,
        ).to_polars()
        return loaded.drop([column for column in added if column in loaded.columns])

    def input_features(
        self,
        entities: Rows,
        inputs: str | None = None,
        event_timestamp_column: str | None = None,
    ) -> TypedJob[dict]:
        """
        Loads the input features for a set of entities, keyed by the model's entity keys.
        """
        from aligned.retrieval_job import RetrievalJob

        async def load() -> pl.LazyFrame:
            df = await self._load_inputs(
                _to_polars(entities), inputs, event_timestamp_column
            )
            return df.lazy()

        job = RetrievalJob.from_lazy_function(
            load, self.base.model.predictions_view.request(self.meta.name)
        )
        return TypedJob(dict, job)

    # -- Running a model -------------------------------------------------------

    def _resolve_predictor(
        self, using: ExposedModel | Predictor | None
    ) -> ExposedModel | Predictor:
        predictor = using or self.meta.default_model
        if predictor is None:
            raise ValueError(
                f"'{self.contract.__name__}' has no default model. "
                "Pass `using=...`, or set `default_model=...` in the @model decorator."
            )
        return predictor

    async def _resolve_version(
        self, predictor: ExposedModel | Predictor, using: Any, version: str | None
    ) -> str:
        from aligned.exposed_model.interface import VersionedModel

        if version is not None:
            return version
        if using is None and self.meta.default_version is not None:
            return self.meta.default_version
        if isinstance(predictor, VersionedModel):
            try:
                return await predictor.model_version()
            except NotImplementedError:
                pass
        return getattr(predictor, "__name__", type(predictor).__name__)

    def _prediction_column(self) -> str:
        "The single column to write unnamed predictions (Series, arrays, lists) to."
        targets = [spec.name for spec, _ in target_fields(self.meta)]
        if len(targets) == 1:
            return targets[0]

        excluded = {spec.name for spec in self.meta.entity_fields}
        for marker in (
            m.ModelVersion,
            m.PredictedAt,
            m.CreatedBy,
            m.VerifiedBy,
            m.VerifiedAt,
            m.RecItem,
        ):
            excluded.update(spec.name for spec in self.meta.fields_with(marker))
        candidates = [
            spec.name for spec in self.meta.fields if spec.name not in excluded
        ]
        if len(candidates) == 1:
            return candidates[0]
        raise ValueError(
            f"The model returned a single column of predictions, but '{self.contract.__name__}' "
            f"has multiple output fields {candidates}. Return a DataFrame, or use `rename`."
        )

    def _normalize_output(
        self,
        output: Any,
        inputs: pl.DataFrame,
        rename: dict[str, str] | None,
        version: str,
    ) -> pl.DataFrame:
        import numpy as np

        if isinstance(output, pl.LazyFrame):
            output = output.collect()

        if isinstance(output, pl.DataFrame):
            df = output.rename(
                {k: v for k, v in (rename or {}).items() if k in output.columns}
            )
        else:
            if isinstance(output, pl.Series):
                values = output
            elif isinstance(output, (np.ndarray, list, tuple)):
                values = pl.Series(
                    np.asarray(output).reshape(-1)
                    if isinstance(output, np.ndarray)
                    else list(output)
                )
            else:
                try:
                    import pandas as pd

                    if isinstance(output, (pd.Series, pd.DataFrame)):
                        return self._normalize_output(
                            pl.from_pandas(output), inputs, rename, version
                        )
                except ImportError:
                    pass
                raise TypeError(f"Unsupported prediction output {type(output)}")

            column = (rename or {}).get(
                values.name or "", None
            ) or self._prediction_column()
            df = pl.DataFrame({column: values})

        if df.height != inputs.height:
            raise ValueError(
                f"The model returned {df.height} rows, but got {inputs.height} input rows."
            )

        missing_keys = [
            key
            for key in self.entity_names
            if key not in df.columns and key in inputs.columns
        ]
        if missing_keys:
            df = pl.concat([inputs.select(missing_keys), df], how="horizontal_extend")

        for spec in self.meta.fields_with(m.ModelVersion):
            if spec.name not in df.columns:
                df = df.with_columns(pl.lit(version).alias(spec.name))

        now = datetime.now(timezone.utc)
        for spec in self.meta.fields_with(m.PredictedAt):
            if spec.name not in df.columns:
                df = df.with_columns(pl.lit(now).alias(spec.name))

        # Conformed to the contract after the latency and cost are added
        return df

    def _with_usage(self, df: pl.DataFrame, usage: _Usage) -> pl.DataFrame:
        "Fills Latency and Cost fields that the model did not return itself."
        for spec in self.meta.fields_with(m.Latency):
            if spec.name in df.columns and df[spec.name].null_count() < df.height:
                continue
            marker = spec.require(m.Latency)
            seconds = (
                usage.model_seconds if marker.scope == "model" else usage.total_seconds
            )
            value = seconds * 1000 if marker.unit == "ms" else seconds
            df = df.with_columns(pl.lit(value, pl.Float64).alias(spec.name))

        for spec in self.meta.fields_with(m.Cost):
            if spec.name in df.columns and df[spec.name].null_count() < df.height:
                continue
            marker = spec.require(m.Cost)
            priced = marker.per_row or marker.per_call
            if not priced and usage.recorded_cost is None:
                value = None
            else:
                shared = marker.per_call + (usage.recorded_cost or 0.0)
                value = marker.per_row + shared / max(df.height, 1)
            df = df.with_columns(pl.lit(value, pl.Float64).alias(spec.name))
        return df

    def _conform(self, df: pl.DataFrame) -> pl.DataFrame:
        "Selects and casts the columns in the output contract."
        view = self.base.model.predictions_view
        dtypes = {feature.name: feature.dtype for feature in view.full_schema}
        dtypes.update({feature.name: feature.dtype for feature in view.entities})

        columns = []
        for spec in self.meta.fields:
            if spec.name not in df.columns:
                if spec.is_optional or spec.has_default:
                    columns.append(pl.lit(spec.default).alias(spec.name))
                    continue
                raise ValueError(
                    f"The prediction is missing the column '{spec.name}' in '{self.contract.__name__}'."
                )
            expr = pl.col(spec.name)
            dtype = dtypes.get(spec.name)
            if dtype is not None:
                try:
                    expr = expr.cast(dtype.polars_type)
                except Exception:  # noqa: BLE001
                    pass
            columns.append(expr)
        return df.select(columns)

    async def _run(
        self,
        inputs_df: pl.DataFrame,
        predictor: ExposedModel | Predictor,
        inputs: str | None,
    ) -> Any:
        from aligned.exposed_model.interface import ExposedModel
        from aligned.retrieval_job import RetrievalJob

        if isinstance(predictor, ExposedModel):
            base = self.base.using_version(inputs) if inputs else self.base
            df, added = self._with_table_keys(inputs_df, self.input_refs(inputs))
            job = RetrievalJob.from_convertable(df, base.request().needed_requests)
            output = await predictor.run_polars(job, base)
            return output.drop([column for column in added if column in output.columns])

        features = inputs_df.select(self.input_names(inputs))
        result = predictor(features)
        if inspect.isawaitable(result):
            result = await result
        return result

    def predict(
        self,
        entities: Rows,
        using: ExposedModel | Predictor | None = None,
        version: str | None = None,
        inputs: str | None = None,
        rename: dict[str, str] | None = None,
    ) -> PredictionResult[T]:
        """
        Loads the input features, runs a model, and returns the predictions in the output contract.

        Model versions and prediction timestamps are added automatically.

        ```python
        def my_model(features: pl.DataFrame) -> np.ndarray:
            return booster.predict(features.to_numpy())

        preds = await store.model(EtaPrediction).predict(
            {"trip_id": [1, 2]}, using=my_model, version="xgb-2026-12"
        ).to_polars()
        ```

        Args:
            entities: The entities to predict for. Input features that are included are not loaded.
            using: The model to run. A function that takes a polars DataFrame with the input
                features, and returns a DataFrame, Series, numpy array, or list. Defaults to `default_model`.
            version: The model version to write. Defaults to `default_version`, or the model's own version.
            inputs: The input version to use. Defaults to `default_inputs`.
            rename: Renames output columns of the model, e.g. `{"pred": "duration_s"}`.
        """
        predictor = self._resolve_predictor(using)

        async def compute() -> pl.DataFrame:
            from time import perf_counter

            from aligned.contracts.usage import collect_costs

            used_version = await self._resolve_version(predictor, using, version)
            started = perf_counter()
            inputs_df = await self._load_inputs(_to_polars(entities), inputs)
            model_started = perf_counter()
            with collect_costs() as costs:
                output = await self._run(inputs_df, predictor, inputs)
            finished = perf_counter()

            df = self._normalize_output(output, inputs_df, rename, used_version)
            usage = _Usage(
                model_seconds=finished - model_started,
                total_seconds=finished - started,
                recorded_cost=sum(costs) if costs else None,
            )
            return self._conform(self._with_usage(df, usage))

        return PredictionResult(self, compute)

    # -- Object in, object out ---------------------------------------------------

    def _merge_rows(self, rows: Sequence[Any]) -> dict[str, Any]:
        "Merges dicts and contract instances into one row, keyed by the model's names."
        from pydantic import BaseModel

        merged: dict[str, Any] = {}
        for row in rows:
            if isinstance(row, BaseModel):
                values = row.model_dump()
                other = aligned_meta(type(row))
                if other is not None and other.contract is not self.contract:
                    for other_key, model_key in model_keys_for(
                        self.meta, other
                    ).items():
                        if other_key in values:
                            values[model_key] = values[other_key]
                merged.update(values)
            elif isinstance(row, dict):
                merged.update(row)
            else:
                raise TypeError(f"Expected a dict or a pydantic model, got {type(row)}")
        return merged

    async def _predict_rows(
        self,
        rows: list[dict[str, Any]],
        using: ExposedModel | Predictor | None,
        version: str | None,
        inputs: str | None,
        rename: dict[str, str] | None,
        store_method: StoreMethod | None,
    ) -> pl.DataFrame:
        names = self.input_names(inputs)
        entities = pl.DataFrame(rows)

        missing = [name for name in names if name not in entities.columns]
        if missing:
            missing_keys = [
                key for key in self.entity_names if key not in entities.columns
            ]
            if missing_keys:
                raise ValueError(
                    f"Missing the input features {missing} for '{self.contract.__name__}'. "
                    f"Either pass them, or pass the entity keys {missing_keys} to load them from the online store."
                )
            entities = await self._load_inputs(
                entities, inputs, store=self.store.online()
            )

        result = self.predict(
            entities, using=using, version=version, inputs=inputs, rename=rename
        )
        if store_method is not None:
            return await result.write_online(store_method)
        return await result.to_polars()

    @overload
    async def predict_one(
        self,
        *rows: Any,
        as_dict: Literal[False] = False,
        using: ExposedModel | Predictor | None = None,
        version: str | None = None,
        inputs: str | None = None,
        rename: dict[str, str] | None = None,
        store_method: StoreMethod | None = None,
    ) -> T: ...

    @overload
    async def predict_one(
        self,
        *rows: Any,
        as_dict: Literal[True],
        using: ExposedModel | Predictor | None = None,
        version: str | None = None,
        inputs: str | None = None,
        rename: dict[str, str] | None = None,
        store_method: StoreMethod | None = None,
    ) -> dict[str, Any]: ...

    async def predict_one(
        self,
        *rows: Any,
        as_dict: bool = False,
        using: ExposedModel | Predictor | None = None,
        version: str | None = None,
        inputs: str | None = None,
        rename: dict[str, str] | None = None,
        store_method: StoreMethod | None = None,
    ) -> T | dict[str, Any]:
        """
        Predicts one row, and returns an instance of the output contract.

        The input can be dicts, or instances of the input tables. Entity keys of the input tables
        are mapped to the model's keys. Missing input features are loaded from the online store.

        ```python
        pred = await store.model(EtaPrediction).predict_one(Trip(id=1, distance_km=4.2, ...))
        pred = await store.model(EtaPrediction).predict_one({"trip_id": 1})

        # Serve the latest prediction per entity, or keep every prediction for analytics
        pred = await store.model(EtaPrediction).predict_one({"trip_id": 1}, store_method="upsert")
        ```

        Args:
            store_method: Writes the prediction to the online source.
                `upsert` keeps the latest prediction per entity and model version,
                while `append` keeps every prediction. `None` does not store the prediction.
        """
        df = await self._predict_rows(
            [self._merge_rows(rows)], using, version, inputs, rename, store_method
        )
        if as_dict:
            return df.to_dicts()[0]
        return _models_from(self.contract, df)[0]

    @overload
    async def predict_many(
        self,
        rows: Sequence[Any],
        *,
        as_dict: Literal[False] = False,
        using: ExposedModel | Predictor | None = None,
        version: str | None = None,
        inputs: str | None = None,
        rename: dict[str, str] | None = None,
        store_method: StoreMethod | None = None,
    ) -> list[T]: ...

    @overload
    async def predict_many(
        self,
        rows: Sequence[Any],
        *,
        as_dict: Literal[True],
        using: ExposedModel | Predictor | None = None,
        version: str | None = None,
        inputs: str | None = None,
        rename: dict[str, str] | None = None,
        store_method: StoreMethod | None = None,
    ) -> list[dict[str, Any]]: ...

    async def predict_many(
        self,
        rows: Sequence[Any],
        *,
        as_dict: bool = False,
        using: ExposedModel | Predictor | None = None,
        version: str | None = None,
        inputs: str | None = None,
        rename: dict[str, str] | None = None,
        store_method: StoreMethod | None = None,
    ) -> list[T] | list[dict[str, Any]]:
        "Predicts multiple rows. Each row can be a dict, a contract instance, or a tuple of them."
        merged = [
            self._merge_rows(row if isinstance(row, tuple) else (row,)) for row in rows
        ]
        df = await self._predict_rows(
            merged, using, version, inputs, rename, store_method
        )
        if as_dict:
            return df.to_dicts()
        return _models_from(self.contract, df)

    # -- Writing ------------------------------------------------------------------

    async def _write(
        self,
        df: pl.DataFrame,
        mode: Literal["insert", "upsert"],
        online: bool = False,
    ) -> None:
        location = self.meta.location
        store = self.store
        if online:
            if location not in store.online_sources:
                raise ValueError(
                    f"'{self.contract.__name__}' has no online source. Set `online=...` in the @model decorator."
                )
            store = store.online()
        elif location not in store.sources:
            raise ValueError(
                f"'{self.contract.__name__}' has no output source. Set `output_source=...` in the @model decorator."
            )
        if mode == "insert":
            await store.insert_into(location, df)
        else:
            await store.upsert_into(location, df)

    async def _stored_predictions(
        self, where: Literal["offline", "online"] = "offline"
    ) -> pl.DataFrame:
        "Every stored prediction, from the output source or the online source."
        from aligned.model_store import ModelFeatureStore
        from aligned.sources.in_mem_source import InMemorySource

        location = self.meta.location
        store = self.store

        if where == "online":
            if location not in store.online_sources:
                raise ValueError(
                    f"'{self.contract.__name__}' has no online source to evaluate. "
                    "Set `online=...` in the @model decorator."
                )
            store = store.online()

        source = store.sources.get(location)
        if isinstance(source, InMemorySource) and source.data.is_empty():
            # Nothing has been written yet, so the source may not have a usable schema
            view = self.base.model.predictions_view
            features = [*view.entities, *view.full_schema]
            if view.event_timestamp:
                features.append(view.event_timestamp.as_feature())
            return pl.DataFrame(
                schema={feature.name: feature.dtype.polars_type for feature in features}
            )
        base = ModelFeatureStore(self.base.model, store)
        return await base.all_predictions().to_polars()

    # -- Training and evaluation ---------------------------------------------------

    def training_data(
        self,
        inputs: str | None = None,
        entities: Rows | None = None,
    ) -> TrainingData[T]:
        """
        Loads input features and ground truths.

        By default are all rows in the ground truth table used, and the input features are
        joined point-in-time based on the ground truth's event timestamp.

        ```python
        data = await store.model(EtaPrediction).training_data().verified("human").to_polars()
        datasets = store.model(EtaPrediction).training_data().train_test(train_size=0.8)
        ```
        """
        return TrainingData(self, inputs=inputs, entities=entities)

    def evaluation(
        self,
        prediction_before_truth: bool = True,
        predictions: Literal["offline", "online"] = "offline",
    ) -> Evaluation[T]:
        """
        Joins the stored predictions with the ground truths.

        Every ground truth row is matched with the latest prediction per model version
        made before the ground truth's event timestamp. Entities with repeated events,
        e.g. a daily churn label per user, are therefore evaluated once per event.

        ```python
        metrics = await store.model(EtaPrediction).evaluation().metrics()

        # Predictions served from the online source, ground truths from the offline source
        metrics = await store.model(EtaPrediction).evaluation(predictions="online").metrics()
        ```

        Args:
            prediction_before_truth: Only evaluate predictions made before the ground truth's
                event timestamp. Disable it to evaluate backfilled predictions.
            predictions: Where to read the predictions from. Ground truths are always read
                from the offline sources.
        """
        return Evaluation(
            TrainingData(self, predictions=predictions),
            prediction_before_truth=prediction_before_truth,
            predictions=predictions,
        )


# ---------------------------------------------------------------------------
# Ground truth
# ---------------------------------------------------------------------------


def _provenance_filter(
    meta: ContractMeta, marker: type, kind: str | None, name: str | None, required: bool
) -> pl.Expr | None:
    fields = meta.fields_with(marker)
    if not fields:
        raise ValueError(
            f"'{meta.contract.__name__}' has no field marked with {marker.__name__}()"
        )
    column = pl.col(fields[0].name)
    expr: pl.Expr = column.is_not_null() if required else pl.lit(True)
    if kind is not None:
        expr = expr & column.str.starts_with(f"{kind}:")
    if name is not None:
        expr = expr & column.str.ends_with(f":{name}")
    return expr


@dataclass
class GroundTruthSpine:
    frame: pl.DataFrame
    targets: dict[str, str]
    "{model output field: ground truth column in the frame}"

    event_timestamp: str | None


@dataclass
class TrainingData(Generic[T]):
    model_store: ContractModelStore[T]
    inputs: str | None = None
    entities: Rows | None = None
    filters: list[tuple[type, pl.Expr]] = field(default_factory=list)
    start: datetime | None = None
    end: datetime | None = None

    predictions: Literal["offline", "online"] = "offline"
    "Where shown predictions are read from, when the ground truths are corrections"

    states: tuple[LabelState, ...] | None = None
    "The label states to keep, when the ground truths are corrections"

    @property
    def meta(self) -> ContractMeta:
        return self.model_store.meta

    @property
    def corrections(self) -> m.Corrections | None:
        return corrections_of(self.meta)

    def label_states(self, *states: LabelState) -> TrainingData[T]:
        """
        Only keep ground truths in the given states, when the ground truths are corrections.

        ```python
        .label_states("corrected", "confirmed")   # only rows a user explicitly labeled
        ```
        """
        if self.corrections is None:
            raise ValueError(
                f"'{self.meta.contract.__name__}' has no `Corrections` target, so there are no label states."
            )
        return replace(self, states=states)

    def corrections_only(self) -> TrainingData[T]:
        "Only rows where a user changed or re-selected the prediction. Excludes silent acceptances."
        return self.label_states("corrected", "confirmed")

    def ground_truth_contracts(self) -> list[ContractMeta]:
        contracts: list[ContractMeta] = []
        for _, ref in target_fields(self.meta):
            other = require_meta(ref.contract)
            if not any(existing is other for existing in contracts):
                contracts.append(other)
        if not contracts:
            raise ValueError(
                f"'{self.meta.contract.__name__}' has no Regression or Classification targets."
            )
        return contracts

    def between(self, start: datetime, end: datetime) -> TrainingData[T]:
        """
        Only use ground truths with an event timestamp in the range.

        When the ground truths are corrections, it filters on when the prediction was shown instead.
        """
        return replace(self, start=start, end=end)

    def filter(self, expr: pl.Expr, contract: type | None = None) -> TrainingData[T]:
        "Filters the ground truth rows."
        used = contract or self.ground_truth_contracts()[0].contract
        return replace(self, filters=[*self.filters, (used, expr)])

    def verified(
        self,
        kind: str | None = None,
        by: str | None = None,
        contract: type | None = None,
    ) -> TrainingData[T]:
        """
        Only use ground truths that are verified, optionally by a kind of actor.

        ```python
        .verified()               # verified by anyone
        .verified("human")        # verified by a human
        .verified(by="mats")      # verified by a specific actor
        ```
        """
        used = require_meta(contract) if contract else self.ground_truth_contracts()[0]
        expr = _provenance_filter(used, m.VerifiedBy, kind, by, required=True)
        return replace(self, filters=[*self.filters, (used.contract, expr)])  # type: ignore

    def created_by(
        self,
        kind: str | None = None,
        name: str | None = None,
        contract: type | None = None,
    ) -> TrainingData[T]:
        "Only use ground truths created by a kind of actor, e.g. `created_by('human')`."
        used = require_meta(contract) if contract else self.ground_truth_contracts()[0]
        expr = _provenance_filter(used, m.CreatedBy, kind, name, required=True)
        return replace(self, filters=[*self.filters, (used.contract, expr)])  # type: ignore

    async def ground_truths(self) -> GroundTruthSpine:
        "Loads the ground truth rows, keyed by the model's entity keys."
        store = self.model_store.store
        spine: pl.DataFrame | None = None
        spine_timestamp: str | None = None
        targets: dict[str, str] = {}
        corrections = self.corrections
        contracts = self.ground_truth_contracts()
        if corrections is not None and len(contracts) > 1:
            raise ValueError(
                f"'{self.meta.contract.__name__}' has corrected targets in multiple tables "
                f"{[other.contract.__name__ for other in contracts]}. Use one corrections table."
            )

        for other in contracts:
            if not other.entity_fields:
                raise ValueError(
                    f"'{other.contract.__name__}' has no entity keys, and can therefore not be used as a ground truth."
                )
            df = await store.feature_view(other.name).all().to_polars()

            # Corrections are filtered after they are resolved, as a removed correction
            # would otherwise turn into an accepted prediction
            for contract, expr in self.filters:
                if contract is other.contract and corrections is None:
                    df = df.filter(expr)

            event = other.event_timestamp_field
            if corrections is None and event is not None and (self.start or self.end):
                if self.start:
                    df = df.filter(pl.col(event.name) >= self.start)
                if self.end:
                    df = df.filter(pl.col(event.name) <= self.end)

            keys = model_keys_for(self.meta, other)
            columns: dict[str, str] = dict(keys)
            for spec, ref in target_fields(self.meta):
                if ref.contract is other.contract:
                    columns[ref.column] = ref.column
                    targets[spec.name] = ref.column
            if event is not None:
                columns[event.name] = event.name
            for marker in (m.CreatedBy, m.VerifiedBy, m.VerifiedAt):
                for spec in other.fields_with(marker):
                    columns[spec.name] = spec.name

            df = df.select(
                [pl.col(source).alias(target) for source, target in columns.items()]
            )

            if spine is None:
                spine = df
                spine_timestamp = event.name if event else None
                if spine_timestamp is not None:
                    # Point-in-time joins need a timezone aware timestamp
                    spine = (
                        spine.with_columns(
                            pl.col(spine_timestamp).dt.replace_time_zone("UTC")
                        )
                        if spine.schema[spine_timestamp] == pl.Datetime(time_zone=None)
                        else spine
                    )
            else:
                join_on = list(keys.values())
                new_columns = [
                    column
                    for column in df.columns
                    if column not in spine.columns or column in join_on
                ]
                spine = spine.join(df.select(new_columns), on=join_on, how="left")

        assert spine is not None

        if corrections is not None:
            spine = await self._resolve_corrections(spine, spine_timestamp, corrections)
            if self.start:
                spine = spine.filter(pl.col(SHOWN_AT) >= self.start)
            if self.end:
                spine = spine.filter(pl.col(SHOWN_AT) <= self.end)
            for _, expr in self.filters:
                spine = spine.filter(expr)
            if self.states is not None:
                spine = spine.filter(pl.col(LABEL_STATE).is_in(list(self.states)))

        if self.entities is not None:
            wanted = _to_polars(self.entities)
            join_on = [
                key for key in self.model_store.entity_names if key in wanted.columns
            ]
            spine = wanted.join(spine, on=join_on, how="left")

        return GroundTruthSpine(spine, targets, spine_timestamp)

    async def _resolve_corrections(
        self,
        corrections: pl.DataFrame,
        timestamp: str | None,
        marker: m.Corrections,
    ) -> pl.DataFrame:
        """
        Turns corrections into one ground truth row per shown prediction.

        Each correction belongs to the latest shown prediction of the entity made before it.
        The latest correction of a prediction is used. Shown predictions without a correction
        are accepted after `accept_after`, with the prediction as the ground truth.
        """
        meta = self.meta
        name = meta.contract.__name__
        if timestamp is None:
            raise ValueError(
                f"The ground truths of '{name}' are corrections, and need an EventTimestamp "
                "to know which prediction they correct."
            )
        predicted_at = next((s.name for s in meta.fields_with(m.PredictedAt)), None)
        if predicted_at is None:
            raise ValueError(
                f"'{name}' has corrected targets, and needs a PredictedAt field."
            )
        version = next((s.name for s in meta.fields_with(m.ModelVersion)), None)
        shown = next((s.name for s in meta.fields_with(m.Shown)), None)
        keys = self.model_store.entity_names
        targets = list(
            {ref.column: (spec, ref) for spec, ref in target_fields(meta)}.values()
        )

        predictions = await self.model_store._stored_predictions(self.predictions)
        if shown is not None:
            predictions = predictions.filter(pl.col(shown).fill_null(False))
        elif version is not None and predictions[version].n_unique() > 1:
            raise ValueError(
                f"'{name}' has predictions from multiple model versions, so it is unclear which "
                "prediction was corrected. Add a `Shown()` field that marks the shown predictions."
            )

        def shown_value(spec: Any) -> str:
            return f"{SHOWN_PREFIX}{spec.name}"

        shown_df = (
            predictions.select(
                *[pl.col(key) for key in keys],
                pl.col(predicted_at).alias(SHOWN_AT),
                (pl.col(version) if version else pl.lit(None, pl.Utf8)).alias(
                    SHOWN_VERSION
                ),
                *[pl.col(spec.name).alias(shown_value(spec)) for spec, _ in targets],
            )
            .sort([*keys, SHOWN_AT])
            .with_row_index(SHOWN_ROW)
            # A suggestion is replaced by the next one shown for the same entity
            .with_columns(pl.col(SHOWN_AT).shift(-1).over(keys).alias(NEXT_SHOWN_AT))
        )

        ts_dtype = shown_df.schema[SHOWN_AT]
        ts = pl.col(timestamp)
        if getattr(corrections.schema[timestamp], "time_zone", None) is None:
            ts = ts.dt.replace_time_zone("UTC")
        corrections = corrections.with_columns(ts.cast(ts_dtype))

        matched = (
            corrections.sort(timestamp)
            .join_asof(
                shown_df.select(SHOWN_ROW, *keys, SHOWN_AT).sort(SHOWN_AT),
                left_on=timestamp,
                right_on=SHOWN_AT,
                by=keys,
                strategy="backward",
            )
            .filter(pl.col(SHOWN_ROW).is_not_null())
            .drop([SHOWN_AT, *keys])
            .group_by(SHOWN_ROW, maintain_order=True)
            .last()
            .with_columns(pl.lit(True).alias(HAS_CORRECTION))
        )
        resolved = shown_df.join(matched, on=SHOWN_ROW, how="left")

        has_correction = pl.col(HAS_CORRECTION).fill_null(False)
        unchanged = pl.all_horizontal(
            [
                pl.col(ref.column).is_null()
                | pl.col(ref.column).eq_missing(pl.col(shown_value(spec)))
                for spec, ref in targets
            ]
        )
        accepted_at = pl.col(SHOWN_AT) + marker.accept_after
        now = datetime.now(timezone.utc)
        state = (
            pl.when(has_correction & unchanged)
            .then(pl.lit("confirmed"))
            .when(has_correction)
            .then(pl.lit("corrected"))
            .when(accepted_at <= now)
            .then(pl.lit("accepted"))
            .otherwise(pl.lit("pending"))
        )
        resolved = resolved.with_columns(state.alias(LABEL_STATE))
        is_pending = pl.col(LABEL_STATE) == "pending"

        # Accepted predictions are labeled when the window closes, or when they are
        # replaced by a new suggestion, so the label is matched with the shown prediction
        replaced_at = pl.col(NEXT_SHOWN_AT) - pl.duration(microseconds=1)
        accepted_ts = (
            pl.when(pl.col(NEXT_SHOWN_AT).is_not_null() & (replaced_at < accepted_at))
            .then(replaced_at)
            .otherwise(accepted_at)
        )
        resolved = resolved.with_columns(
            *[
                pl.when(is_pending)
                .then(None)
                .otherwise(pl.coalesce(pl.col(ref.column), pl.col(shown_value(spec))))
                .alias(ref.column)
                for spec, ref in targets
            ],
            pl.when(has_correction)
            .then(pl.col(timestamp))
            .when(pl.col(LABEL_STATE) == "accepted")
            .then(accepted_ts)
            .otherwise(None)
            .alias(timestamp),
        )
        return resolved.drop(
            [
                SHOWN_ROW,
                HAS_CORRECTION,
                NEXT_SHOWN_AT,
                *[shown_value(s) for s, _ in targets],
            ]
        )

    def request(self) -> Any:
        "Describes the returned columns: the model keys, input features, targets and the ground truth timestamp."
        from aligned.request.retrieval_request import RetrievalRequest
        from aligned.schemas.feature import EventTimestamp as EventTimestampSchema

        store = self.model_store.store
        prediction_view = self.model_store.base.model.predictions_view

        def compiled_feature(ref: ColumnRef[Any]) -> Any:
            meta = require_meta(ref.contract)
            view = store.feature_views[meta.name] if meta.kind == "table" else None
            schema = view.request_all.request_result.features if view else set()
            for feature in schema:
                if feature.name == ref.column:
                    return feature
            raise ValueError(f"Unable to find {ref}")

        features = {
            compiled_feature(ref) for ref in self.model_store.input_refs(self.inputs)
        }
        features.update(compiled_feature(ref) for _, ref in target_fields(self.meta))

        event_timestamp = None
        spine = self.ground_truth_contracts()[0]
        if spine.event_timestamp_field is not None:
            event_timestamp = EventTimestampSchema(
                name=spine.event_timestamp_field.name
            )

        return RetrievalRequest(
            name=f"{self.meta.name}_training_data",
            location=self.meta.location,
            entities=set(prediction_view.entities),
            features=features,
            derived_features=set(),
            event_timestamp=event_timestamp,
        )

    def job(self) -> SupervisedJob:
        "The data as the existing `SupervisedJob`, so `train_test`, `train_test_validate` etc. are available."
        from aligned.retrieval_job import RetrievalJob, SupervisedJob

        request = self.request()

        async def load() -> pl.LazyFrame:
            ground_truth = await self.ground_truths()
            frame = ground_truth.frame
            # Corrected labels describe the shown prediction, so use the inputs the model saw
            timestamp = (
                SHOWN_AT if SHOWN_AT in frame.columns else ground_truth.event_timestamp
            )
            df = await self.model_store._load_inputs(
                frame,
                self.inputs,
                event_timestamp_column=timestamp,
            )
            return df.drop([c for c in HIDDEN_COLUMNS if c in df.columns]).lazy()

        loaded = RetrievalJob.from_lazy_function(load, request)
        targets = {ref.column for _, ref in target_fields(self.meta)}
        return SupervisedJob(loaded, target_columns=targets)

    async def to_polars(self) -> pl.DataFrame:
        "Entity keys, input features, ground truths and provenance columns."
        df = await self.job().job.to_polars()
        targets = [ref.column for _, ref in target_fields(self.meta)]
        return df.filter(pl.all_horizontal([pl.col(t).is_not_null() for t in targets]))

    async def to_pandas(self) -> Any:
        return (await self.to_polars()).to_pandas()

    async def features_and_targets(self) -> tuple[pl.DataFrame, pl.DataFrame]:
        "The input features (X) and the ground truths (y), in the declared input order."
        df = await self.to_polars()
        targets = list(dict.fromkeys(ref.column for _, ref in target_fields(self.meta)))
        return df.select(self.model_store.input_names(self.inputs)), df.select(targets)

    def train_test(self, train_size: float) -> Any:
        return self.job().train_test(train_size)

    def train_test_validate(self, train_size: float, validate_size: float) -> Any:
        return self.job().train_test_validate(train_size, validate_size)


@dataclass
class _Usage:
    model_seconds: float
    total_seconds: float
    recorded_cost: float | None


@dataclass
class _Evaluated:
    predictions: pl.DataFrame
    truth: pl.DataFrame
    truth_ts: str | None
    joined: pl.DataFrame
    states: pl.DataFrame | None = None


LabelState = Literal["corrected", "confirmed", "accepted", "pending"]
LABEL_STATE = "label_state"
SHOWN_AT = "__shown_at"
SHOWN_VERSION = "__shown_version"
SHOWN_ROW = "__shown_row"
SHOWN_PREFIX = "__shown__"
NEXT_SHOWN_AT = "__next_shown_at"
HAS_CORRECTION = "__has_correction"
HIDDEN_COLUMNS = (SHOWN_AT, SHOWN_VERSION)

TRUTH_SUFFIX = "__truth"
PREDICTION_ROW = "__prediction_row"
TRUTH_ROW = "__truth_row"
LABELED_AT = "__labeled_at"
IS_LABELED = "__is_labeled"


@dataclass
class Evaluation(Generic[T]):
    ground_truth: TrainingData[T]
    model_versions: list[str] | None = None
    prediction_before_truth: bool = True
    features: tuple[ColumnRef[Any], ...] = ()
    "Extra columns from other contracts, joined onto every row"

    predictions: Literal["offline", "online"] = "offline"
    "Where to read the predictions from"

    @property
    def meta(self) -> ContractMeta:
        return self.ground_truth.meta

    def between(self, start: datetime, end: datetime) -> Evaluation[T]:
        return replace(self, ground_truth=self.ground_truth.between(start, end))

    def verified(self, kind: str | None = None, by: str | None = None) -> Evaluation[T]:
        return replace(self, ground_truth=self.ground_truth.verified(kind, by))

    def created_by(
        self, kind: str | None = None, name: str | None = None
    ) -> Evaluation[T]:
        return replace(self, ground_truth=self.ground_truth.created_by(kind, name))

    def for_versions(self, *versions: str) -> Evaluation[T]:
        return replace(self, model_versions=list(versions))

    def label_states(self, *states: LabelState) -> Evaluation[T]:
        "Only evaluate ground truths in the given states, when the ground truths are corrections."
        return replace(self, ground_truth=self.ground_truth.label_states(*states))

    def corrections_only(self) -> Evaluation[T]:
        "Only evaluate rows a user changed or re-selected, to avoid counting silence as agreement."
        return replace(self, ground_truth=self.ground_truth.corrections_only())

    def with_features(self, *columns: Any) -> Evaluation[T]:
        """
        Adds columns from other contracts to the evaluation rows, e.g. to group by them,
        or to use them in a custom metric. Values are loaded as of the ground truth's event timestamp.

        ```python
        evaluation = store.model(EtaPrediction).evaluation().with_features(col(Trip).hour)
        ```
        """
        refs = tuple(as_column_ref(column) for column in columns)
        return replace(self, features=(*self.features, *refs))

    @property
    def version_column(self) -> str | None:
        return next((spec.name for spec in self.meta.fields_with(m.ModelVersion)), None)

    @property
    def predicted_at_column(self) -> str | None:
        return next((spec.name for spec in self.meta.fields_with(m.PredictedAt)), None)

    async def to_polars(self) -> pl.DataFrame:
        """
        Predictions joined with their ground truths.

        Every ground truth row is matched with the latest prediction per model version
        made before the ground truth's event timestamp, or the latest prediction at all
        when `prediction_before_truth=False`. Ground truths without a matching prediction,
        and rows where every ground truth is missing, are removed.

        Ground truth columns that collide with a prediction column get a `__truth` suffix.
        """
        evaluated = await self._evaluate()
        return evaluated.joined.drop(PREDICTION_ROW)

    async def _predictions(self) -> pl.DataFrame:
        "All stored predictions, with a row index."
        model_store = self.ground_truth.model_store
        predictions = await model_store._stored_predictions(self.predictions)

        if self.model_versions and self.version_column:
            predictions = predictions.filter(
                pl.col(self.version_column).is_in(self.model_versions)
            )
        return predictions.with_row_index(PREDICTION_ROW)

    async def _ground_truths(
        self, predictions: pl.DataFrame
    ) -> tuple[pl.DataFrame, str | None, pl.DataFrame | None]:
        """
        Ground truths keyed by the model's entity keys, where colliding columns are suffixed.
        Returns the frame, the name of its event timestamp column, and the label state
        of every shown prediction when the ground truths are corrections.
        """
        keys = self.ground_truth.model_store.entity_names
        truth = await self.ground_truth.ground_truths()
        states = None
        if LABEL_STATE in truth.frame.columns:
            states = truth.frame.select(SHOWN_VERSION, LABEL_STATE)
        frame = truth.frame.drop(
            [c for c in HIDDEN_COLUMNS if c in truth.frame.columns]
        ).rename(
            {
                column: f"{column}{TRUTH_SUFFIX}"
                for column in truth.frame.columns
                if column in predictions.columns and column not in keys
            }
        )
        truth_columns = self._truth_columns(frame)
        if truth_columns:
            frame = frame.filter(
                pl.any_horizontal(
                    [pl.col(column).is_not_null() for column in truth_columns]
                )
            )

        timestamp = truth.event_timestamp
        if timestamp is not None and timestamp not in frame.columns:
            timestamp = f"{timestamp}{TRUTH_SUFFIX}"
        if timestamp is None or timestamp not in frame.columns:
            return frame, None, states

        predicted_at = self.predicted_at_column
        if predicted_at and predicted_at in predictions.columns:
            # Align the time zones and units, so the timestamps can be compared
            dtype = predictions.schema[predicted_at]
            column = pl.col(timestamp)
            if getattr(frame.schema[timestamp], "time_zone", None) is None:
                column = column.dt.replace_time_zone("UTC")
            frame = frame.with_columns(column.cast(dtype))
        return frame, timestamp, states

    async def _evaluate(self) -> _Evaluated:
        "Loads the predictions and ground truths, and joins them."
        model_store = self.ground_truth.model_store
        predictions = await self._predictions()
        truth, truth_ts, states = await self._ground_truths(predictions)

        keys = model_store.entity_names
        version = self.version_column
        predicted_at = self.predicted_at_column
        by = [*keys, *([version] if version and version in predictions.columns else [])]

        use_time = (
            self.prediction_before_truth
            and predicted_at is not None
            and predicted_at in predictions.columns
            and truth_ts is not None
        )

        if use_time:
            assert predicted_at is not None and truth_ts is not None
            # One row per ground truth and model version, matched with the latest
            # prediction made at or before the ground truth's event timestamp
            pairs = predictions.select(by).unique()
            joined = (
                truth.join(pairs, on=keys, how="inner")
                .sort(truth_ts)
                .join_asof(
                    predictions.sort(predicted_at),
                    left_on=truth_ts,
                    right_on=predicted_at,
                    by=by,
                    strategy="backward",
                )
                .filter(pl.col(PREDICTION_ROW).is_not_null())
            )
        else:
            truth = truth.with_row_index(TRUTH_ROW)
            joined = truth.join(predictions, on=keys, how="inner")
            if predicted_at and predicted_at in joined.columns:
                group = [TRUTH_ROW, *([version] if version in joined.columns else [])]
                joined = (
                    joined.sort(predicted_at)
                    .group_by(group, maintain_order=True)
                    .last()
                )
            joined = joined.drop(TRUTH_ROW)

        if self.features:
            joined = await model_store._load_columns(
                joined,
                self.features,
                event_timestamp_column=truth_ts if truth_ts in joined.columns else None,
            )

        prediction_columns = [
            column for column in predictions.columns if column in joined.columns
        ]
        first = [*by, *[c for c in prediction_columns if c not in by]]
        joined = joined.select([*first, *[c for c in joined.columns if c not in first]])
        return _Evaluated(predictions, truth, truth_ts, joined, states)

    async def coverage(
        self, by: Any | Sequence[Any] | None | EllipsisType = ...
    ) -> pl.DataFrame:
        """
        How many predictions have received a ground truth.

        A prediction counts as labeled when its entity has a ground truth at or after the
        prediction time, or at any time when `prediction_before_truth=False`.
        With `between(start, end)` only predictions made in the window are counted.

        Recent predictions are expected to have a lower coverage when labels are delayed.

        ```
        ┌───────────────┬───────────────┬───────────┬────────────────┐
        │ model_version ┆ n_predictions ┆ n_labeled ┆ label_coverage │
        ```

        Args:
            by: Prediction columns to group by. Defaults to the model version column.
        """
        predictions = await self._predictions()
        truth, truth_ts, states = await self._ground_truths(predictions)
        group_columns = self._coverage_columns(by, predictions)
        if group_columns is None:
            raise ValueError(
                f"Coverage can only be grouped by prediction columns: {predictions.columns}"
            )
        return self._coverage(predictions, truth, truth_ts, group_columns, states)

    def _coverage_columns(self, by: Any, predictions: pl.DataFrame) -> list[str] | None:
        "The group columns for coverage, or None when they are not all prediction columns."
        if by is ...:
            return (
                [self.version_column]
                if self.version_column in predictions.columns
                else []
            )
        if by is None:
            return []
        keys = [by] if isinstance(by, (str, pl.Expr, ColumnRef)) else list(by)
        columns = [key for key in keys if isinstance(key, str)]
        if len(columns) == len(keys) and all(c in predictions.columns for c in columns):
            return columns
        return None

    def _coverage(
        self,
        predictions: pl.DataFrame,
        truth: pl.DataFrame,
        truth_ts: str | None,
        group_columns: list[str],
        states: pl.DataFrame | None = None,
    ) -> pl.DataFrame:
        keys = self.ground_truth.model_store.entity_names
        predicted_at = self.predicted_at_column

        gt = self.ground_truth
        if predicted_at and predicted_at in predictions.columns:
            if gt.start:
                predictions = predictions.filter(pl.col(predicted_at) >= gt.start)
            if gt.end:
                predictions = predictions.filter(pl.col(predicted_at) <= gt.end)

        truth_keys = truth.select([*keys, *([truth_ts] if truth_ts else [])])
        if (
            self.prediction_before_truth
            and predicted_at
            and predicted_at in predictions.columns
            and truth_ts
        ):
            labeled = (
                predictions.sort(predicted_at)
                .join_asof(
                    truth_keys.rename({truth_ts: LABELED_AT}).sort(LABELED_AT),
                    left_on=predicted_at,
                    right_on=LABELED_AT,
                    by=keys,
                    strategy="forward",
                )
                .with_columns(pl.col(LABELED_AT).is_not_null().alias(IS_LABELED))
            )
        else:
            labeled = predictions.join(
                truth_keys.select(keys)
                .unique()
                .with_columns(pl.lit(True).alias(IS_LABELED)),
                on=keys,
                how="left",
            ).with_columns(pl.col(IS_LABELED).fill_null(False))

        aggregations = [
            pl.len().alias("n_predictions"),
            pl.col(IS_LABELED).sum().alias("n_labeled"),
            pl.col(IS_LABELED).mean().alias("label_coverage"),
            *self._usage_aggregations(predictions),
        ]
        if not group_columns:
            coverage = labeled.select(aggregations)
        else:
            coverage = (
                labeled.group_by(group_columns).agg(aggregations).sort(group_columns)
            )

        state_counts = self._state_counts(states, group_columns)
        if state_counts is None:
            return coverage
        if not group_columns:
            return pl.concat([coverage, state_counts], how="horizontal")
        # Only the shown version has label states, so other versions get nulls
        return coverage.join(state_counts, on=group_columns, how="left")

    def _usage_aggregations(self, predictions: pl.DataFrame) -> list[pl.Expr]:
        "Latency percentiles and costs over every prediction, labeled or not."
        aggregations: list[pl.Expr] = []
        for spec in self.meta.fields_with(m.Latency):
            if spec.name in predictions.columns:
                column = pl.col(spec.name)
                aggregations.extend(
                    [
                        column.mean().alias(f"{spec.name}_mean"),
                        column.quantile(0.5).alias(f"{spec.name}_p50"),
                        column.quantile(0.95).alias(f"{spec.name}_p95"),
                    ]
                )
        for spec in self.meta.fields_with(m.Cost):
            if spec.name in predictions.columns:
                column = pl.col(spec.name)
                aggregations.extend(
                    [
                        column.sum().alias(f"{spec.name}_total"),
                        column.mean().alias(f"{spec.name}_mean"),
                    ]
                )
        return aggregations

    def _state_counts(
        self, states: pl.DataFrame | None, group_columns: list[str]
    ) -> pl.DataFrame | None:
        "Counts of every label state among the shown predictions."
        version = self.version_column
        if states is None or not set(group_columns).issubset({version}):
            return None
        if self.model_versions:
            states = states.filter(pl.col(SHOWN_VERSION).is_in(self.model_versions))

        state = pl.col(LABEL_STATE)
        resolved = (state != "pending").sum()
        aggregations = [
            (state == "pending").sum().alias("n_pending"),
            (state == "corrected").sum().alias("n_corrected"),
            (state == "confirmed").sum().alias("n_confirmed"),
            (state == "accepted").sum().alias("n_accepted"),
            pl.when(resolved > 0)
            .then(state.is_in(["accepted", "confirmed"]).sum() / resolved)
            .otherwise(None)
            .alias("acceptance_rate"),
        ]
        if not group_columns:
            return states.select(aggregations)
        return (
            states.rename({SHOWN_VERSION: group_columns[0]})
            .with_columns(pl.col(group_columns[0]).cast(pl.Utf8))
            .group_by(group_columns)
            .agg(aggregations)
        )

    def _truth_column(self, df: pl.DataFrame, ground_truth: ColumnRef[Any]) -> str:
        "The name of a ground truth column in the evaluation frame."
        collides = any(spec.name == ground_truth.column for spec in self.meta.fields)
        if collides:
            return f"{ground_truth.column}{TRUTH_SUFFIX}"
        return ground_truth.column

    def _truth_columns(self, df: pl.DataFrame) -> list[str]:
        columns = [self._truth_column(df, ref) for _, ref in target_fields(self.meta)]
        return [column for column in dict.fromkeys(columns) if column in df.columns]

    def _target_data(self, df: pl.DataFrame) -> list[TargetData]:
        "The scored rows for every target in the frame."
        targets: list[TargetData] = []

        def scored(prediction: str, truth: str) -> pl.DataFrame:
            return df.filter(
                pl.col(truth).is_not_null() & pl.col(prediction).is_not_null()
            )

        for spec, ref in target_fields(self.meta):
            truth = self._truth_column(df, ref)
            if truth not in df.columns:
                continue
            regression = spec.has(m.Regression)
            targets.append(
                TargetData(
                    name=spec.name,
                    kind="regression" if regression else "classification",
                    rows=scored(spec.name, truth),
                    prediction_column=spec.name,
                    truth_column=truth,
                    positive=None
                    if regression or df.schema[truth] != pl.Boolean
                    else True,
                )
            )

        for spec in self.meta.fields_with(m.ProbabilityOf):
            marker = spec.require(m.ProbabilityOf)
            truth = self._truth_column(df, as_column_ref(marker.target))
            if truth not in df.columns:
                continue
            targets.append(
                TargetData(
                    name=spec.name,
                    kind="probability",
                    rows=scored(spec.name, truth),
                    prediction_column=spec.name,
                    truth_column=truth,
                    positive=marker.value,
                )
            )
        return targets

    async def targets(self) -> dict[str, TargetData]:
        """
        The raw scored data points for every target, keyed by the output field name.
        """
        return {data.name: data for data in self._target_data(await self.to_polars())}

    async def target(self, field: Any) -> TargetData:
        """
        The raw scored data points of one target, e.g. to inspect false positives.

        ```python
        data = await store.model(FraudPrediction).evaluation().target(col(FraudPrediction).is_fraud)
        data.false_positives()
        ```

        Args:
            field: The output field, as `col(Output).field` or its name.
        """
        name = field if isinstance(field, str) else as_column_ref(field).column
        targets = await self.targets()
        if name not in targets:
            raise ValueError(
                f"'{name}' is not a prediction target in '{self.meta.contract.__name__}'. "
                f"Expected one of {list(targets)}"
            )
        return targets[name]

    async def metrics(
        self,
        by: Any | Sequence[Any] | None | EllipsisType = ...,
        custom: Sequence[Metric | MetricFunction]
        | Mapping[str, MetricFunction]
        | None = None,
        defaults: bool = True,
    ) -> pl.DataFrame:
        """
        Computes metrics for every target, grouped by the model version by default.

        Rows with a missing ground truth are not scored, and `<target>_n` is the number
        of scored rows for each target.

        - Regression: mae, rmse, bias, mape, r2
        - Classification: accuracy, precision, recall, f1
        - Probabilities: brier, log_loss, auc

        When grouping by prediction columns only, e.g. the model version, are the label coverage
        columns `n_predictions`, `n_labeled` and `label_coverage` included. See `coverage()`.

        ```python
        await evaluation.metrics()                                   # per model version
        await evaluation.metrics(by=None)                            # everything
        await evaluation.metrics(by=["model_version", col(Trip).hour])
        await evaluation.metrics(by=(pl.col("labeled_by").str.split(":").list.first()).alias("labeler"))
        await evaluation.metrics(custom={"fp": lambda t: t.false_positives().height})
        ```

        Args:
            by: Columns to group by. Names, `col(...)` references, which are loaded when needed,
                or aliased polars expressions. Defaults to the model version column.
            custom: Custom metrics, in addition to the ones in `@model(metrics=...)`.
            defaults: Whether to compute the default metrics.
        """
        if by is ...:
            keys: list[GroupKey] = [self.version_column] if self.version_column else []
        elif by is None:
            keys = []
        elif isinstance(by, (str, pl.Expr, ColumnRef)):
            keys = [by]
        else:
            keys = list(by)  # type: ignore

        refs = [key for key in keys if isinstance(key, ColumnRef)]
        evaluation = self.with_features(*refs) if refs else self
        evaluated = await evaluation._evaluate()
        df = evaluated.joined.drop(PREDICTION_ROW)

        group_columns: list[str] = []
        for key in keys:
            if isinstance(key, pl.Expr):
                name = key.meta.output_name()
                df = df.with_columns(key.alias(name))
            elif isinstance(key, ColumnRef):
                name = key.column
            else:
                name = key
            if name not in df.columns:
                raise ValueError(
                    f"Unable to group by '{name}'. Available columns: {df.columns}. "
                    "Use `col(Contract).column` to load columns from other contracts."
                )
            group_columns.append(name)

        metrics = [*as_metrics(self.meta.metrics), *as_metrics(custom)]

        def compute(group: pl.DataFrame) -> dict[str, Any]:
            row: dict[str, Any] = {"n": group.height}
            for data in self._target_data(group):
                values: dict[str, Any] = {"n": data.n}
                if defaults:
                    values.update(data.default_metrics())
                for custom_metric in metrics:
                    values.update(custom_metric.compute(data))
                row.update(
                    {f"{data.name}_{key}": value for key, value in values.items()}
                )
            return row

        if not group_columns:
            result = pl.DataFrame([compute(df)])
        else:
            rows = [
                {**dict(zip(group_columns, key)), **compute(group)}
                for key, group in df.partition_by(
                    group_columns, as_dict=True, maintain_order=True
                ).items()
            ]
            result = pl.DataFrame(rows) if rows else pl.DataFrame()

        # Label coverage can only be computed when grouping by prediction columns,
        # as predictions without a ground truth have no ground truth columns
        coverage_columns = self._coverage_columns(by, evaluated.predictions)
        if coverage_columns is not None and coverage_columns == group_columns:
            coverage = self._coverage(
                evaluated.predictions,
                evaluated.truth,
                evaluated.truth_ts,
                coverage_columns,
                evaluated.states,
            )
            if not coverage_columns:
                result = pl.concat([coverage, result], how="horizontal")
            elif result.is_empty():
                result = coverage.with_columns(pl.lit(0).alias("n"))
            else:
                # A full join keeps model versions that have no ground truths yet
                result = coverage.join(
                    result, on=coverage_columns, how="full", coalesce=True
                ).with_columns(pl.col("n").fill_null(0))

            first = [
                *coverage_columns,
                *[c for c in coverage.columns if c not in coverage_columns],
                "n",
            ]
            result = result.select(
                [*first, *[c for c in result.columns if c not in first]]
            )

        if group_columns and not result.is_empty():
            return result.sort(group_columns, nulls_last=True)
        return result


# ---------------------------------------------------------------------------
# Store-less prediction
# ---------------------------------------------------------------------------


async def predict(
    contract: type[T],
    *rows: Any,
    using: ExposedModel | Predictor | None = None,
    version: str | None = None,
    inputs: str | None = None,
    rename: dict[str, str] | None = None,
) -> T:
    """
    Runs a model contract on fully specified inputs, without a configured store.

    ```python
    pred = await predict(EtaPrediction, {"trip_id": 1, "distance_km": 4.2, "hour": 8})
    ```
    """
    from aligned.feature_store import ContractStore

    meta = require_meta(contract)
    store = ContractStore.empty()
    for refs in meta.inputs.values():
        for ref in refs:
            other = ref if isinstance(ref, type) else getattr(ref, "contract", None)
            if (
                other is not None
                and aligned_meta(other) is not None
                and require_meta(other).name not in store.feature_views
            ):
                store.add(other)
    for spec, ref in target_fields(meta):
        if require_meta(ref.contract).name not in store.feature_views:
            store.add(ref.contract)
    return await store.model(contract).predict_one(
        *rows, using=using, version=version, inputs=inputs, rename=rename
    )
