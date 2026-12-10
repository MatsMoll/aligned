from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Annotated, Literal, Optional

import numpy as np
import polars as pl
import pytest
from pydantic import BaseModel, Field

from aligned import Float32 as AlignedFloat32
from aligned.contracts import (
    Classification,
    Corrections,
    Cost,
    CreatedBy,
    EntityKey,
    EventTimestamp,
    Indexed,
    Int16,
    Latency,
    ModelVersion,
    PredictedAt,
    ProbabilityOf,
    References,
    Regression,
    Shown,
    Vector,
    VerifiedBy,
    assert_valid,
    check,
    col,
    model,
    predict,
    record_cost,
    table,
)
from aligned.contracts.check import ContractValidationError
from aligned.contracts.store import ContractModelStore
from aligned.contracts.decorators import require_meta
from aligned.contracts.introspect import (
    fields_of,
    infer_dtype_name,
    narrowest_int_dtype,
)
from aligned.compiler.model import ModelContractWrapper
from aligned.feature_store import ContractStore
from aligned.feature_view.feature_view import FeatureViewWrapper
from aligned.schemas.feature_view import CompiledFeatureView
from aligned.schemas.model import Model as ModelSchema
from aligned.schemas.vector_storage import VectorStorage
from aligned.sources.in_mem_source import InMemorySource

# Trips end in the future, so predictions made in the tests are made before the ground truth
NOW = datetime.now(timezone.utc) + timedelta(days=1)


trip_data = pl.DataFrame(
    {
        "id": [1, 2, 3, 4],
        "distance_km": [1.0, 10.0, 5.0, 20.0],
        "hour": [8, 17, 12, 23],
        "duration_s": [120.0, 900.0, 500.0, None],
        "ended_at": [NOW - timedelta(hours=i) for i in range(4)],
    }
)


@table(source=InMemorySource(trip_data), description="Completed taxi trips")
class Trip(BaseModel):
    id: Annotated[int, EntityKey()]
    distance_km: Annotated[float, Field(ge=0, le=500, description="Haversine distance")]
    hour: Annotated[int, Field(ge=0, le=23)]
    duration_s: Annotated[Optional[float], Field(ge=0)] = None
    ended_at: Annotated[datetime, EventTimestamp()]


label_data = pl.DataFrame(
    {
        "trip_id": [1, 2, 3],
        "is_long": [False, True, True],
        "labeled_by": ["human:mats", "bot:rules@1", "human:kari"],
        "verified_by": ["human:kari", None, None],
    }
)


@table(source=InMemorySource(label_data))
class LongTripLabel(BaseModel):
    trip_id: Annotated[int, EntityKey(), References(col(Trip).id)]
    is_long: bool
    labeled_by: Annotated[str, CreatedBy()]
    verified_by: Annotated[Optional[str], VerifiedBy()] = None


def eta_model(features: pl.DataFrame) -> np.ndarray:
    return (features["distance_km"] * 60).to_numpy()


@model(
    inputs={
        "v1": [col(Trip).distance_km],
        "v2": [col(Trip).distance_km, col(Trip).hour],
    },
    default_inputs="v2",
    output_source=InMemorySource.empty(),
    online=InMemorySource.empty(),
    default_model=eta_model,
    default_version="linear-1",
)
class EtaPrediction(BaseModel):
    trip_id: Annotated[int, EntityKey(), References(col(Trip).id)]
    duration_s: Annotated[float, Field(ge=0), Regression(col(Trip).duration_s)]
    model_version: Annotated[str, ModelVersion()]
    predicted_at: Annotated[datetime, PredictedAt()]


@model(inputs=[col(Trip).distance_km], output_source=InMemorySource.empty())
class LongTripPrediction(BaseModel):
    trip_id: Annotated[int, EntityKey(), References(col(Trip).id)]
    is_long: Annotated[bool, Classification(col(LongTripLabel).is_long)]
    p_long: Annotated[
        float, Field(ge=0, le=1), ProbabilityOf(col(LongTripLabel).is_long, True)
    ]
    model_version: Annotated[str, ModelVersion()]


def compiled_view(contract: type) -> CompiledFeatureView:
    wrapper = require_meta(contract).wrapper()
    assert isinstance(wrapper, FeatureViewWrapper)
    return wrapper.compile()


def compiled_model(contract: type) -> ModelSchema:
    wrapper = require_meta(contract).wrapper()
    assert isinstance(wrapper, ModelContractWrapper)
    return wrapper.compile()


def store() -> ContractStore:
    contract_store = ContractStore.with_contracts(
        Trip, LongTripLabel, EtaPrediction, LongTripPrediction
    )
    # A fresh online source per store, so tests do not share predictions
    return contract_store.use_source(EtaPrediction, InMemorySource.empty(), online=True)


# ---------------------------------------------------------------------------
# Declaration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "lower,upper,expected",
    [
        (0, 23, "uint8"),
        (0, 255, "uint8"),
        (0, 256, "uint16"),
        (-1, 100, "int8"),
        (-200, 100, "int16"),
        (0, 2**32, "uint64"),
        (None, 10, "int64"),
        (0, None, "int64"),
    ],
)
def test_narrowest_int_dtype(
    lower: int | None, upper: int | None, expected: str
) -> None:
    assert narrowest_int_dtype(lower, upper) == expected


def test_dtype_inference() -> None:
    class Example(BaseModel):
        exclusive: Annotated[int, Field(gt=-1, lt=256)]
        explicit: Annotated[int, Field(ge=0, le=10), Int16()]
        factory: Annotated[float, AlignedFloat32()]
        plain: float
        category: Literal["a", "b"]
        small_literal: Literal[1, 2, 3]

    dtypes = {spec.name: infer_dtype_name(spec) for spec in fields_of(Example)}
    assert dtypes["exclusive"] == "uint8"
    assert dtypes["explicit"] == "int16"
    assert dtypes["plain"] == "float64"
    assert dtypes["category"] == "string"
    assert dtypes["small_literal"] == "uint8"

    @table()
    class ExampleTable(Example):
        id: Annotated[int, EntityKey()]

    view = compiled_view(ExampleTable)
    features = {feature.name: feature for feature in view.features}
    assert features["factory"].dtype.name == "float32"
    assert {c.name for c in features["category"].constraints or set()} == {"in_domain"}


def test_table_compiles_into_feature_view() -> None:
    view = compiled_view(Trip)

    assert view.name == "trip"
    assert view.description == "Completed taxi trips"
    assert [entity.name for entity in view.entities] == ["id"]
    assert view.event_timestamp is not None and view.event_timestamp.name == "ended_at"

    features = {feature.name: feature for feature in view.features}
    assert features["hour"].dtype.name == "uint8"
    assert features["distance_km"].description == "Haversine distance"
    assert {c.name for c in features["distance_km"].constraints or set()} == {
        "lower_bound_inc",
        "upper_bound_inc",
    }
    assert "optional" in {c.name for c in features["duration_s"].constraints or set()}


def test_entity_resolution() -> None:
    sqlmodel = pytest.importorskip("sqlmodel")

    @table()
    class WithPrimaryKey(sqlmodel.SQLModel, table=True):  # type: ignore
        id: int = sqlmodel.Field(primary_key=True)
        value: float

    @table()
    class WithMarker(sqlmodel.SQLModel, table=True):  # type: ignore
        surrogate: int = sqlmodel.Field(primary_key=True)
        business_key: Annotated[str, EntityKey()]

    @table()
    class Composite(sqlmodel.SQLModel, table=True):  # type: ignore
        a: int = sqlmodel.Field(primary_key=True)
        b: int = sqlmodel.Field(primary_key=True)

    @table()
    class Keyless(BaseModel):
        value: float

    def entities(contract: type) -> set[str]:
        return {entity.name for entity in compiled_view(contract).entities}

    assert entities(WithPrimaryKey) == {"id"}
    assert entities(WithMarker) == {"business_key"}
    assert entities(Composite) == {"a", "b"}
    assert entities(Keyless) == set()
    assert require_meta(WithPrimaryKey).name == "withprimarykey"


def test_col_validates_field_names() -> None:
    ref = col(Trip).distance_km
    assert str(ref) == "Trip.distance_km"  # type: ignore
    assert ref.feature_reference().identifier == "feature_view:trip:distance_km"  # type: ignore

    with pytest.raises(AttributeError):
        col(Trip).distance  # type: ignore


def test_model_compiles_into_model_contract() -> None:
    compiled = compiled_model(EtaPrediction)
    view = compiled.predictions_view

    assert compiled.features.default_version == "v2"
    assert set(compiled.features.versions) == {"v1", "v2"}
    assert view.regression_targets is not None
    assert [target.estimating.identifier for target in view.regression_targets] == [
        "feature_view:trip:duration_s"
    ]
    assert view.model_version_column is not None
    assert (
        view.event_timestamp is not None and view.event_timestamp.name == "predicted_at"
    )

    classifier = compiled_model(LongTripPrediction).predictions_view
    assert classifier.classification_targets is not None
    target = next(iter(classifier.classification_targets))
    assert target.estimating.identifier == "feature_view:long_trip_label:is_long"
    assert {prob.feature.name for prob in target.class_probabilities} == {"p_long"}


def test_check_finds_issues() -> None:
    assert_valid(Trip, LongTripLabel, EtaPrediction, LongTripPrediction)

    @table()
    class Keyless(BaseModel):
        value: str

    @model(inputs=[col(Trip).hour])
    class Invalid(BaseModel):
        some_id: Annotated[int, EntityKey()]
        pred: Annotated[float, Regression(col(Keyless).value)]
        p: Annotated[float, ProbabilityOf(col(LongTripLabel).is_long, "yes")]

    messages = [issue.message for issue in check(Invalid) if issue.severity == "error"]
    assert any("regression needs numeric" in message for message in messages)
    assert any("no entity keys" in message for message in messages)
    assert any("Unable to join 'Trip'" in message for message in messages)
    assert any("needs a Classification" in message for message in messages)
    assert any("not of the ground truth type" in message for message in messages)

    with pytest.raises(ContractValidationError):
        assert_valid(Invalid)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_table_store_loads_models() -> None:
    trips = await store().table(Trip).all().to_models()

    assert len(trips) == 4
    assert isinstance(trips[0], Trip)
    assert {trip.id for trip in trips} == {1, 2, 3, 4}


@pytest.mark.asyncio
async def test_input_features_maps_model_keys() -> None:
    df = (
        await store()
        .model(EtaPrediction)
        .input_features({"trip_id": [2, 1]})
        .to_polars()
    )

    assert df.sort("trip_id")["distance_km"].to_list() == [1.0, 10.0]
    assert "id" not in df.columns


@pytest.mark.asyncio
async def test_training_data_uses_ground_truth_spine() -> None:
    df = await store().model(EtaPrediction).training_data().to_polars()

    # Trip 4 has no ground truth yet
    assert sorted(df["trip_id"].to_list()) == [1, 2, 3]
    assert {"distance_km", "hour", "duration_s"}.issubset(df.columns)

    v1 = (
        await store()
        .model(EtaPrediction)
        .training_data(inputs="v1")
        .features_and_targets()
    )
    assert v1[0].columns == ["distance_km"]
    assert v1[1].columns == ["duration_s"]


@pytest.mark.asyncio
async def test_training_data_provenance_filters() -> None:
    model = store().model(LongTripPrediction)

    verified = await model.training_data().verified().to_polars()
    assert verified["trip_id"].to_list() == [1]

    by_humans = await model.training_data().created_by("human").to_polars()
    assert sorted(by_humans["trip_id"].to_list()) == [1, 3]

    by_bots = await model.training_data().created_by("bot", "rules@1").to_polars()
    assert by_bots["trip_id"].to_list() == [2]


@pytest.mark.asyncio
async def test_training_data_is_a_supervised_job() -> None:
    datasets = store().model(EtaPrediction).training_data().train_test(train_size=0.5)
    train = await datasets.train.to_polars()

    assert train.target_columns == {"duration_s"}


# ---------------------------------------------------------------------------
# Predicting
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_predict_with_default_model() -> None:
    df = await store().model(EtaPrediction).predict({"trip_id": [1, 2]}).to_polars()

    assert df.columns == ["trip_id", "duration_s", "model_version", "predicted_at"]
    assert df.sort("trip_id")["duration_s"].to_list() == [60.0, 600.0]
    assert df["model_version"].unique().to_list() == ["linear-1"]


@pytest.mark.asyncio
async def test_predict_with_function_and_rename() -> None:
    def model_fn(features: pl.DataFrame) -> pl.DataFrame:
        assert features.columns == ["distance_km"]
        return features.select(pred=pl.col("distance_km") * 2)

    df = await (
        store()
        .model(EtaPrediction)
        .predict(
            {"trip_id": [1]},
            using=model_fn,
            version="v-test",
            inputs="v1",
            rename={"pred": "duration_s"},
        )
        .to_polars()
    )
    assert df["duration_s"].to_list() == [2.0]
    assert df["model_version"].to_list() == ["v-test"]


@pytest.mark.asyncio
async def test_predict_one_from_dict_and_instance() -> None:
    eta = store().model(EtaPrediction)

    pred = await eta.predict_one({"trip_id": 10, "distance_km": 2.0, "hour": 3})
    assert isinstance(pred, EtaPrediction)
    assert pred.duration_s == 120.0
    assert pred.model_version == "linear-1"

    trip = Trip(id=11, distance_km=3.0, hour=4, ended_at=NOW)
    from_trip = await eta.predict_one(trip)
    assert from_trip.trip_id == 11
    assert from_trip.duration_s == 180.0

    as_dict = await eta.predict_one(
        {"trip_id": 10, "distance_km": 2.0, "hour": 3}, as_dict=True
    )
    assert as_dict["duration_s"] == 120.0

    many = await eta.predict_many([{"trip_id": 1, "distance_km": 1.0, "hour": 1}, trip])
    assert [p.trip_id for p in many] == [1, 11]


@pytest.mark.asyncio
async def test_predict_one_fills_missing_features_online() -> None:
    online_trips = trip_data.with_columns(pl.col("distance_km") * 100)
    contract_store = store().use_source(Trip, online_trips, online=True)

    pred = await contract_store.model(EtaPrediction).predict_one({"trip_id": 2})
    # Uses the online source, not the offline one
    assert pred.duration_s == 10.0 * 100 * 60


@pytest.mark.asyncio
async def test_predict_one_without_keys_or_features_fails() -> None:
    with pytest.raises(ValueError, match="Missing the input features"):
        await store().model(EtaPrediction).predict_one({"distance_km": 1.0})


@pytest.mark.asyncio
async def test_storeless_predict() -> None:
    pred = await predict(EtaPrediction, {"trip_id": 1, "distance_km": 1.5, "hour": 2})
    assert pred.duration_s == 90.0


@pytest.mark.asyncio
async def test_store_online_and_evaluate() -> None:
    contract_store = store()
    eta = contract_store.model(EtaPrediction)

    await eta.predict({"trip_id": [1, 2, 3]}).upsert_online()
    online = (
        await contract_store.online()
        .model(EtaPrediction)
        .base.all_predictions()
        .to_polars()
    )
    assert online.height == 3

    await eta.predict({"trip_id": [1, 2, 3]}).store()
    await eta.predict(
        {"trip_id": [1, 2, 3]}, using=lambda df: df["distance_km"] * 50, version="v2"
    ).store()

    evaluation = await eta.evaluation().to_polars()
    assert "duration_s__truth" in evaluation.columns

    # Predictions made after the ground truth are ignored by default
    past = store().use_source(
        Trip, trip_data.with_columns(pl.col("ended_at") - timedelta(days=30))
    )
    past_eta = past.model(EtaPrediction)
    await past_eta.predict({"trip_id": [1]}).store()
    assert (await past_eta.evaluation().to_polars()).is_empty()
    assert (
        await past_eta.evaluation(prediction_before_truth=False).to_polars()
    ).height == 1

    metrics = await eta.evaluation().metrics()
    assert metrics.columns[:5] == [
        "model_version",
        "n_predictions",
        "n_labeled",
        "label_coverage",
        "n",
    ]
    by_version = {row["model_version"]: row for row in metrics.to_dicts()}
    assert set(by_version) == {"linear-1", "v2"}
    # Ground truths are 120, 900 and 500 seconds
    expected_mae = (abs(60 - 120) + abs(600 - 900) + abs(300 - 500)) / 3
    assert by_version["linear-1"]["duration_s_mae"] == pytest.approx(expected_mae)


@pytest.mark.asyncio
async def test_classification_with_probability() -> None:
    def classifier(features: pl.DataFrame) -> pl.DataFrame:
        p_long = (features["distance_km"] / 10).clip(0, 1)
        return pl.DataFrame({"is_long": p_long > 0.5, "p_long": p_long})

    long_trips = store().model(LongTripPrediction)
    await long_trips.predict(
        {"trip_id": [1, 2, 3]}, using=classifier, version="c1"
    ).store()

    metrics = await long_trips.evaluation().metrics()
    row = metrics.to_dicts()[0]
    assert row["is_long_accuracy"] == pytest.approx(2 / 3)
    assert row["p_long_brier"] == pytest.approx(
        ((0.1 - 0) ** 2 + (1 - 1) ** 2 + (0.5 - 1) ** 2) / 3
    )


# ---------------------------------------------------------------------------
# Tooling
# ---------------------------------------------------------------------------

TYPING_FIXTURE = """
from typing import Annotated
from pydantic import BaseModel
from aligned.contracts import col, table, model, EntityKey, Regression, References
from aligned.feature_store import ContractStore


@table()
class Trip(BaseModel):
    id: Annotated[int, EntityKey()]
    duration_s: float


@model(inputs=[col(Trip).duration_s])
class Eta(BaseModel):
    trip_id: Annotated[int, EntityKey(), References(col(Trip).id)]
    duration_s: Annotated[float, Regression(col(Trip).duraton_s)]


async def usage(store: ContractStore) -> None:
    pred: Eta = await store.model(Eta).predict_one({"trip_id": 1})
    rows: list[Trip] = await store.table(Trip).all().to_models()
    wrong: int = await store.model(Eta).predict_one({"trip_id": 1})
"""


def test_type_checker_catches_column_typos(tmp_path) -> None:  # noqa: ANN001
    import shutil
    import subprocess
    import sys
    from pathlib import Path

    pyright = shutil.which("pyright") or str(Path(sys.executable).parent / "pyright")
    if not Path(pyright).exists():
        pytest.skip("pyright is not installed")

    fixture = tmp_path / "fixture.py"
    fixture.write_text(TYPING_FIXTURE)
    result = subprocess.run(
        [pyright, "--pythonpath", sys.executable, str(fixture)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    errors = [line for line in result.stdout.splitlines() if "- error:" in line]

    assert len(errors) == 2, result.stdout
    assert '"duraton_s"' in errors[0]
    assert '"Eta" is not assignable to declared type "int"' in errors[1]


def test_check_cli(tmp_path, monkeypatch) -> None:  # noqa: ANN001
    from click.testing import CliRunner

    from aligned.cli import cli

    (tmp_path / "contracts_fixture.py").write_text(
        "from aligned.contracts.tests.test_contracts import Trip, LongTripLabel, EtaPrediction\n"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))

    result = CliRunner().invoke(cli, ["check", "contracts_fixture"])
    assert result.exit_code == 0, result.output
    assert "Checked 3 contracts" in result.output


# ---------------------------------------------------------------------------
# Evaluation details
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_evaluation_skips_missing_ground_truths() -> None:
    eta = store().model(EtaPrediction)
    # Trip 4 has not ended, so it has no ground truth yet
    await eta.predict({"trip_id": [1, 2, 3, 4]}).store()

    evaluation = await eta.evaluation().to_polars()
    assert sorted(evaluation["trip_id"].to_list()) == [1, 2, 3]

    row = (await eta.evaluation().metrics()).to_dicts()[0]
    assert row["n"] == 3
    assert row["duration_s_n"] == 3


@pytest.mark.asyncio
async def test_probability_keeps_declared_dtype() -> None:
    probability = next(
        feature
        for feature in compiled_model(LongTripPrediction).predictions_view.features
        if feature.name == "p_long"
    )
    assert probability.dtype.name == "float64"

    long_trips = store().model(LongTripPrediction)
    df = await long_trips.predict(
        {"trip_id": [1]},
        using=lambda df: pl.DataFrame({"is_long": [False], "p_long": [0.1]}),
    ).to_polars()
    assert df.schema["p_long"] == pl.Float64


def test_regression_metrics() -> None:
    from aligned.contracts.metrics import regression_metrics

    result = regression_metrics(pl.Series([2.0, 4.0, 6.0]), pl.Series([1.0, 4.0, 7.0]))
    assert result["mae"] == pytest.approx(2 / 3)
    assert result["rmse"] == pytest.approx((2 / 3) ** 0.5)
    assert result["bias"] == pytest.approx(0.0)
    assert result["mape"] == pytest.approx((1 + 0 + 1 / 7) / 3)
    # Sum of squared errors 2, total sum of squares 18
    assert result["r2"] == pytest.approx(1 - 2 / 18)

    zeros = regression_metrics(pl.Series([1.0]), pl.Series([0.0]))
    assert zeros["mape"] is None
    assert zeros["r2"] is None


def test_classification_metrics() -> None:
    from aligned.contracts.metrics import classification_metrics

    binary = classification_metrics(
        pl.Series([True, True, False, False]), pl.Series([True, False, True, False])
    )
    assert binary == {"accuracy": 0.5, "precision": 0.5, "recall": 0.5, "f1": 0.5}

    # Always predicting the majority class gives a high accuracy, but no recall
    majority = classification_metrics(
        pl.Series([False] * 10), pl.Series([True] + [False] * 9)
    )
    assert majority["accuracy"] == pytest.approx(0.9)
    assert majority["recall"] == 0.0
    assert majority["precision"] is None
    assert majority["f1"] is None

    multiclass = classification_metrics(
        pl.Series(["a", "a", "b", "c"]), pl.Series(["a", "b", "b", "c"])
    )
    # a: p=0.5 r=1, b: p=1 r=0.5, c: p=1 r=1
    assert multiclass["precision"] == pytest.approx((0.5 + 1 + 1) / 3)
    assert multiclass["recall"] == pytest.approx((1 + 0.5 + 1) / 3)


def test_probability_metrics() -> None:
    import math

    from aligned.contracts.metrics import probability_metrics

    result = probability_metrics(
        pl.Series([0.9, 0.8, 0.3, 0.1]), pl.Series([True, False, True, False]), True
    )
    assert result["brier"] == pytest.approx((0.01 + 0.64 + 0.49 + 0.01) / 4)
    assert result["log_loss"] == pytest.approx(
        -(math.log(0.9) + math.log(0.2) + math.log(0.3) + math.log(0.9)) / 4
    )
    # Positive pairs ranked above negatives: (0.9 > 0.8), (0.9 > 0.1), (0.3 > 0.1) out of 4
    assert result["auc"] == pytest.approx(3 / 4)

    one_class = probability_metrics(
        pl.Series([0.2, 0.4]), pl.Series([True, True]), True
    )
    assert one_class["auc"] is None


# ---------------------------------------------------------------------------
# Grouping, raw data points and custom metrics
# ---------------------------------------------------------------------------


def long_trip_classifier(features: pl.DataFrame) -> pl.DataFrame:
    # Trip 1: p=0.1 -> False (truth False), trip 2: p=1.0 -> True (truth True),
    # trip 3: p=0.5 -> False (truth True)
    p_long = (features["distance_km"] / 10).clip(0, 1)
    return pl.DataFrame({"is_long": p_long > 0.5, "p_long": p_long})


async def evaluated_eta() -> ContractModelStore[EtaPrediction]:
    eta = store().model(EtaPrediction)
    await eta.predict({"trip_id": [1, 2, 3]}).store()
    await eta.predict(
        {"trip_id": [1, 2, 3]}, using=lambda df: df["distance_km"] * 50, version="v2"
    ).store()
    return eta


async def evaluated_long_trips() -> ContractModelStore[LongTripPrediction]:
    long_trips = store().model(LongTripPrediction)
    await long_trips.predict(
        {"trip_id": [1, 2, 3]}, using=long_trip_classifier, version="c1"
    ).store()
    return long_trips


@pytest.mark.asyncio
async def test_metrics_grouping() -> None:
    eta = await evaluated_eta()

    by_default = await eta.evaluation().metrics()
    assert by_default["model_version"].to_list() == ["linear-1", "v2"]

    overall = await eta.evaluation().metrics(by=None)
    assert overall.height == 1
    assert overall["n"].to_list() == [6]

    # Columns in other contracts are loaded automatically
    by_hour = await eta.evaluation().metrics(by=["model_version", col(Trip).hour])
    assert by_hour.columns[:3] == ["model_version", "hour", "n"]
    assert by_hour.height == 6
    assert by_hour["n"].to_list() == [1] * 6

    rush_hour = (
        pl.col("hour").is_between(7, 9) | pl.col("hour").is_between(16, 18)
    ).alias("rush_hour")
    by_expression = (
        await eta.evaluation().with_features(col(Trip).hour).metrics(by=rush_hour)
    )
    assert dict(zip(by_expression["rush_hour"], by_expression["n"])) == {
        False: 2,
        True: 4,
    }

    with pytest.raises(ValueError, match="Unable to group by 'unknown'"):
        await eta.evaluation().metrics(by="unknown")


@pytest.mark.asyncio
async def test_metrics_grouped_by_provenance() -> None:
    long_trips = await evaluated_long_trips()

    labeler_kind = pl.col("labeled_by").str.split(":").list.first().alias("labeler")
    metrics = await long_trips.evaluation().metrics(by=labeler_kind)
    assert dict(zip(metrics["labeler"], metrics["is_long_n"])) == {"bot": 1, "human": 2}


@pytest.mark.asyncio
async def test_target_data_exposes_raw_data_points() -> None:
    long_trips = await evaluated_long_trips()
    evaluation = long_trips.evaluation()

    is_long = await evaluation.target(col(LongTripPrediction).is_long)
    assert is_long.kind == "classification"
    assert is_long.true_positives()["trip_id"].to_list() == [2]
    assert is_long.false_negatives()["trip_id"].to_list() == [3]
    assert is_long.false_positives().is_empty()
    assert is_long.true_negatives()["trip_id"].to_list() == [1]
    # Rows include provenance columns, which helps when debugging labels
    assert is_long.false_negatives()["labeled_by"].to_list() == ["human:kari"]

    matrix = is_long.confusion_matrix()
    assert matrix.to_dicts() == [
        {"truth": False, "prediction": False, "count": 1},
        {"truth": True, "prediction": False, "count": 1},
        {"truth": True, "prediction": True, "count": 1},
    ]

    p_long = await evaluation.target("p_long")
    assert p_long.kind == "probability"
    assert p_long.false_negatives().is_empty()
    assert p_long.with_threshold(0.6).false_negatives()["trip_id"].to_list() == [3]

    eta = await evaluated_eta()
    duration = await eta.evaluation().for_versions("linear-1").target("duration_s")
    largest = duration.largest_errors(1)
    assert largest["trip_id"].to_list() == [2]
    assert largest["error"].to_list() == [-300.0]

    from aligned.contracts import MetricNotApplicable

    with pytest.raises(MetricNotApplicable):
        duration.false_positives()


@pytest.mark.asyncio
async def test_custom_metrics() -> None:
    from aligned.contracts import TargetData, metric

    long_trips = await evaluated_long_trips()

    @metric(kinds=["classification", "probability"])
    def missed(data: TargetData) -> int:
        return data.false_negatives().height

    @metric(target=col(LongTripPrediction).p_long)
    def threshold_sweep(data: TargetData) -> dict[str, float | None]:
        return {
            f"recall_at_{threshold}": data.with_threshold(threshold)
            .true_positives()
            .height
            / float(data.actual_positive().sum())
            for threshold in (0.5, 0.9)
        }

    row = (
        await long_trips.evaluation().metrics(
            custom=[missed, threshold_sweep, lambda data: data.n * 2], defaults=False
        )
    ).to_dicts()[0]

    assert row["is_long_missed"] == 1
    assert row["p_long_missed"] == 0
    assert row["p_long_threshold_sweep_recall_at_0.5"] == 1.0
    assert row["p_long_threshold_sweep_recall_at_0.9"] == 0.5
    assert "is_long_threshold_sweep_recall_at_0.5" not in row
    assert row["is_long_<lambda>"] == 6
    assert "is_long_accuracy" not in row

    # False positives do not apply to regression, so the metric is skipped
    eta = await evaluated_eta()
    regression = (
        await eta.evaluation().metrics(
            custom={"fp": lambda data: data.false_positives().height}
        )
    ).to_dicts()[0]
    assert "duration_s_fp" not in regression
    assert "duration_s_mae" in regression


@pytest.mark.asyncio
async def test_contract_level_metrics() -> None:
    from aligned.contracts import TargetData, metric

    @metric(target="duration_s")
    def p90_abs_error(data: TargetData) -> float | None:
        return data.error.abs().quantile(0.9)

    @model(
        inputs=[col(Trip).distance_km],
        output_source=InMemorySource.empty(),
        default_model=eta_model,
        metrics=[p90_abs_error],
    )
    class EtaWithMetrics(BaseModel):
        trip_id: Annotated[int, EntityKey(), References(col(Trip).id)]
        duration_s: Annotated[float, Regression(col(Trip).duration_s)]
        model_version: Annotated[str, ModelVersion()]
        predicted_at: Annotated[datetime, PredictedAt()]

    eta = ContractStore.with_contracts(Trip, EtaWithMetrics).model(EtaWithMetrics)
    await eta.predict({"trip_id": [1, 2, 3]}).store()

    row = (await eta.evaluation().metrics()).to_dicts()[0]
    assert row["duration_s_p90_abs_error"] == 300.0


@pytest.mark.asyncio
async def test_online_evaluation_with_shadow_model() -> None:
    contract_store = store()
    eta = contract_store.model(EtaPrediction)

    # Serving: one prediction per request, written to the online source
    for trip_id in [1, 2, 3]:
        await eta.predict_one({"trip_id": trip_id}, store_method="upsert")

    # A shadow model predicts the same entities under its own version
    await eta.predict(
        {"trip_id": [1, 2, 3]},
        using=lambda df: df["distance_km"] * 50,
        version="shadow",
    ).upsert_online()

    # The online source keeps the latest prediction per entity and model version
    await eta.predict({"trip_id": [1]}).upsert_online()
    online = contract_store.online().model(EtaPrediction)
    assert (await online.base.all_predictions().to_polars()).height == 6

    metrics = await online.evaluation().metrics()
    assert metrics["model_version"].to_list() == ["linear-1", "shadow"]
    assert metrics["duration_s_n"].to_list() == [3, 3]

    # Nothing was written to the offline output source
    assert (await eta.evaluation().to_polars()).is_empty()


# ---------------------------------------------------------------------------
# Store methods, online evaluation, repeated events and label coverage
# ---------------------------------------------------------------------------

DAY = timedelta(days=1)
T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


@table(
    source=InMemorySource(pl.DataFrame({"user_id": [1, 2, 3], "n_orders": [5, 1, 0]}))
)
class User(BaseModel):
    user_id: Annotated[int, EntityKey()]
    n_orders: int


# Repeated events: a churn label is observed for the same user multiple times
churn_labels = pl.DataFrame(
    {
        "user_id": [1, 1, 2],
        "churned": [False, True, False],
        "observed_at": [T0 + DAY, T0 + 3 * DAY, T0 + 2 * DAY],
    }
)


@table(source=InMemorySource(churn_labels))
class ChurnLabel(BaseModel):
    user_id: Annotated[int, EntityKey()]
    churned: bool
    observed_at: Annotated[datetime, EventTimestamp()]


@model(inputs=[col(User).n_orders], output_source=InMemorySource.empty())
class ChurnPrediction(BaseModel):
    user_id: Annotated[int, EntityKey()]
    churned: Annotated[bool, Classification(col(ChurnLabel).churned)]
    model_version: Annotated[str, ModelVersion()]
    predicted_at: Annotated[datetime, PredictedAt()]


async def churn_store() -> ContractStore:
    contract_store = ContractStore.with_contracts(User, ChurnLabel, ChurnPrediction)
    predictions = pl.DataFrame(
        {
            "user_id": [1, 1, 2, 3, 1],
            "churned": [False, True, False, True, True],
            "model_version": ["v1", "v1", "v1", "v1", "v2"],
            # v2 only predicts after every label was observed
            "predicted_at": [T0, T0 + 2 * DAY, T0 + DAY, T0, T0 + 4 * DAY],
        }
    )
    await contract_store.insert_into(
        require_meta(ChurnPrediction).location, predictions
    )
    return contract_store


@pytest.mark.asyncio
async def test_store_methods_upsert_and_append() -> None:
    contract_store = store()
    eta = contract_store.model(EtaPrediction)

    for _ in range(2):
        await eta.predict_one({"trip_id": 1}, store_method="append")
    online = contract_store.online().model(EtaPrediction).base
    assert (await online.all_predictions().to_polars()).height == 2

    upsert_store = store()
    upserting = upsert_store.model(EtaPrediction)
    for _ in range(2):
        await upserting.predict_one({"trip_id": 1}, store_method="upsert")
    upsert_online = upsert_store.online().model(EtaPrediction).base
    assert (await upsert_online.all_predictions().to_polars()).height == 1

    # Batch predictions can also choose
    await upserting.predict({"trip_id": [1, 2]}).append_online()
    assert (await upsert_online.all_predictions().to_polars()).height == 3

    with pytest.raises(ValueError, match="has no online source"):
        await (
            store()
            .model(LongTripPrediction)
            .predict_one(
                {"trip_id": 1, "distance_km": 1.0},
                using=long_trip_classifier,
                store_method="upsert",
            )
        )


@pytest.mark.asyncio
async def test_online_evaluation_reads_ground_truth_offline() -> None:
    # The online trip source only has the latest feature values, and no ground truth
    online_trips = trip_data.with_columns(
        pl.lit(None, dtype=pl.Float64).alias("duration_s")
    )
    contract_store = store().use_source(Trip, online_trips, online=True)
    eta = contract_store.model(EtaPrediction)

    await eta.predict({"trip_id": [1, 2, 3]}).upsert_online()

    online = await eta.evaluation(predictions="online").metrics()
    assert online["duration_s_n"].to_list() == [3]
    assert online["n_predictions"].to_list() == [3]

    # Reading everything from the online sources finds no ground truths
    all_online = contract_store.online().model(EtaPrediction)
    assert (await all_online.evaluation().to_polars()).is_empty()

    # Nothing was written offline
    assert (await eta.evaluation().to_polars()).is_empty()


@pytest.mark.asyncio
async def test_evaluation_handles_repeated_events() -> None:
    churn = (await churn_store()).model(ChurnPrediction)

    evaluation = (await churn.evaluation().to_polars()).sort("user_id", "observed_at")
    # Every label is matched with the latest prediction made before it
    assert evaluation.select(
        "user_id", "model_version", "churned", "churned__truth"
    ).to_dicts() == [
        {
            "user_id": 1,
            "model_version": "v1",
            "churned": False,
            "churned__truth": False,
        },
        {"user_id": 1, "model_version": "v1", "churned": True, "churned__truth": True},
        {
            "user_id": 2,
            "model_version": "v1",
            "churned": False,
            "churned__truth": False,
        },
    ]

    # Backtests match every label with the latest prediction per version, at any time
    backtest = await churn.evaluation(prediction_before_truth=False).to_polars()
    assert dict(backtest.group_by("model_version").len().iter_rows()) == {
        "v1": 3,
        "v2": 2,
    }


@pytest.mark.asyncio
async def test_label_coverage() -> None:
    churn = (await churn_store()).model(ChurnPrediction)

    coverage = await churn.evaluation().coverage()
    assert coverage.to_dicts() == [
        # User 3 never got a label
        {
            "model_version": "v1",
            "n_predictions": 4,
            "n_labeled": 3,
            "label_coverage": 0.75,
        },
        # Predicted after every label was observed
        {
            "model_version": "v2",
            "n_predictions": 1,
            "n_labeled": 0,
            "label_coverage": 0.0,
        },
    ]

    metrics = await churn.evaluation().metrics()
    rows = {row["model_version"]: row for row in metrics.to_dicts()}
    assert rows["v1"]["label_coverage"] == 0.75
    assert rows["v1"]["n"] == 3
    # Versions without any ground truth are still reported
    assert rows["v2"]["n"] == 0
    assert rows["v2"]["churned_accuracy"] is None

    overall = await churn.evaluation().metrics(by=None)
    assert overall["n_predictions"].to_list() == [5]

    # Only predictions made in the window are counted
    window = await churn.evaluation().between(T0 + DAY, T0 + 5 * DAY).coverage(by=None)
    assert window["n_predictions"].to_list() == [3]

    # Grouping by ground truth columns can not include coverage
    by_truth = await churn.evaluation().metrics(by="churned__truth")
    assert "label_coverage" not in by_truth.columns

    with pytest.raises(
        ValueError, match="Coverage can only be grouped by prediction columns"
    ):
        await churn.evaluation().coverage(by="churned__truth")


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------


@dataclass
class FakeVectorStorage(VectorStorage):
    name: str = "docs"
    type_name: str = "fake-vector-storage"


documents = pl.DataFrame(
    {
        "id": [1, 2],
        "title": ["Cheap flights", "Fjord cruises"],
        "vector": [[0.1, 0.2, 0.3], [0.3, 0.2, 0.1]],
    }
)


@table(source=InMemorySource(documents))
class Document(BaseModel):
    id: Annotated[int, EntityKey()]
    title: str
    vector: Annotated[
        list[float], Vector(3), Indexed(FakeVectorStorage(), metadata=["title"])
    ]


def embed_titles(df: pl.DataFrame) -> list[list[float]]:
    return [[float(len(title)), 0.0, 1.0] for title in df["title"]]


@model(
    inputs=[col(Document).title], default_model=embed_titles, default_version="len-1"
)
class TitleEmbedding(BaseModel):
    doc_id: Annotated[int, EntityKey(), References(col(Document).id)]
    vector: Annotated[list[float], Vector(3)]
    model_version: Annotated[str, ModelVersion()]
    predicted_at: Annotated[datetime, PredictedAt()]


def test_vector_compiles_to_embedding() -> None:
    spec = next(spec for spec in fields_of(Document) if spec.name == "vector")
    assert infer_dtype_name(spec) == "embedding-3"

    view = compiled_view(Document)
    vector = next(feature for feature in view.features if feature.name == "vector")
    assert vector.dtype.is_embedding
    assert vector.dtype.embedding_size() == 3

    assert len(view.indexes or []) == 1
    index = (view.indexes or [])[0]
    assert index.vector_dim == 3
    assert index.vector.name == "vector"
    assert [feature.name for feature in index.metadata] == ["title"]
    assert [entity.name for entity in index.entities] == ["id"]
    assert isinstance(index.storage, FakeVectorStorage)

    output = compiled_model(TitleEmbedding).predictions_view
    assert [feature.name for feature in output.embeddings()] == ["vector"]

    assert check(Document, TitleEmbedding) == []


@pytest.mark.asyncio
async def test_vectors_load_and_predict() -> None:
    contract_store = ContractStore.with_contracts(Document, TitleEmbedding)

    docs = await contract_store.table(Document).all().to_models()
    assert [doc.vector for doc in docs] == documents["vector"].to_list()

    embedding = await contract_store.model(TitleEmbedding).predict_one(
        {"doc_id": 1, "title": "Oslo"}
    )
    assert embedding.vector == [4.0, 0.0, 1.0]
    assert embedding.model_version == "len-1"

    many = (
        await contract_store.model(TitleEmbedding)
        .predict({"doc_id": [1, 2]})
        .to_polars()
    )
    assert many["vector"].to_list() == [[13.0, 0.0, 1.0], [13.0, 0.0, 1.0]]


def test_vector_checks() -> None:
    @table(source=InMemorySource.empty())
    class BadVectors(BaseModel):
        id: Annotated[int, EntityKey()]
        text: Annotated[str, Vector(3)]
        no_vector: Annotated[list[float], Indexed(FakeVectorStorage())]
        bad_metadata: Annotated[
            list[float], Vector(3), Indexed(FakeVectorStorage(), metadata=["missing"])
        ]

    messages = {issue.field: issue.message for issue in check(BadVectors)}
    assert "must be a list of floats" in messages["text"]
    assert "need a `Vector(size)` marker" in messages["no_vector"]
    assert "Unknown index metadata column 'missing'" in messages["bad_metadata"]

    @model(inputs=[col(Document).title])
    class IndexedOutput(BaseModel):
        doc_id: Annotated[int, EntityKey(), References(col(Document).id)]
        vector: Annotated[list[float], Vector(3), Indexed(FakeVectorStorage())]

    issues = check(IndexedOutput)
    assert any(
        "only supported on @table contracts" in issue.message for issue in issues
    )
    with pytest.raises(ValueError, match="only supported on @table contracts"):
        compiled_model(IndexedOutput)


# ---------------------------------------------------------------------------
# Corrections: only changed suggestions are stored, silence means accepted
# ---------------------------------------------------------------------------

HOUR = timedelta(hours=1)
RECENT = datetime.now(timezone.utc) - HOUR


@table(
    source=InMemorySource(
        pl.DataFrame({"id": [1, 2, 3, 4, 5], "subject": ["a", "b", "c", "d", "e"]})
    )
)
class Ticket(BaseModel):
    id: Annotated[int, EntityKey()]
    subject: str


category_changes = pl.DataFrame(
    {
        "ticket_id": [2, 3],
        "category": ["account", "bug"],
        "changed_by": ["human:kari", "human:ola"],
        "changed_at": [T0 + HOUR, T0 + 2 * HOUR],
    }
)


@table(source=InMemorySource(category_changes))
class CategoryChange(BaseModel):
    ticket_id: Annotated[int, EntityKey(), References(col(Ticket).id)]
    category: str
    changed_by: Annotated[str, CreatedBy()]
    changed_at: Annotated[datetime, EventTimestamp()]


@model(inputs=[col(Ticket).subject], output_source=InMemorySource.empty())
class TicketCategory(BaseModel):
    ticket_id: Annotated[int, EntityKey(), References(col(Ticket).id)]
    category: Annotated[
        str,
        Classification(col(CategoryChange).category),
        Corrections(accept_after=timedelta(hours=24)),
    ]
    shown: Annotated[bool, Shown()]
    model_version: Annotated[str, ModelVersion()]
    predicted_at: Annotated[datetime, PredictedAt()]


@model(inputs=[col(Ticket).subject], output_source=InMemorySource.empty())
class UnshownTicketCategory(BaseModel):
    ticket_id: Annotated[int, EntityKey(), References(col(Ticket).id)]
    category: Annotated[
        str, Classification(col(CategoryChange).category), Corrections()
    ]
    model_version: Annotated[str, ModelVersion()]
    predicted_at: Annotated[datetime, PredictedAt()]


triage_predictions = pl.DataFrame(
    {
        "ticket_id": [1, 2, 3, 4, 5, 5, 1, 2, 3, 4],
        "category": ["billing", "bug", "bug", "other", "billing", "account"]
        + ["billing", "account", "other", "other"],
        "shown": [True] * 6 + [False] * 4,
        "model_version": ["v3"] * 6 + ["v4"] * 4,
        "predicted_at": [T0, T0, T0, RECENT, T0, T0 + 2 * HOUR] + [T0, T0, T0, RECENT],
    }
)
# ticket 1: accepted · 2: corrected · 3: confirmed · 4: pending
# ticket 5: a suggestion replaced by a new one, both accepted


async def triage_store() -> ContractStore:
    contract_store = ContractStore.with_contracts(
        Ticket, CategoryChange, TicketCategory, UnshownTicketCategory
    )
    for contract in (TicketCategory, UnshownTicketCategory):
        await contract_store.insert_into(
            require_meta(contract).location, triage_predictions
        )
    return contract_store


@pytest.mark.asyncio
async def test_corrections_resolve_label_states() -> None:
    triage = (await triage_store()).model(TicketCategory)

    evaluation = await triage.evaluation().for_versions("v3").to_polars()
    rows = evaluation.sort("ticket_id", "predicted_at").select(
        "ticket_id", "category", "category__truth", "label_state"
    )
    assert rows.rows() == [
        (1, "billing", "billing", "accepted"),
        (2, "bug", "account", "corrected"),
        (3, "bug", "bug", "confirmed"),
        (5, "billing", "billing", "accepted"),
        (5, "account", "account", "accepted"),
    ]


@pytest.mark.asyncio
async def test_corrections_metrics_and_shadow_models() -> None:
    triage = (await triage_store()).model(TicketCategory)

    metrics = {
        row["model_version"]: row
        for row in (await triage.evaluation().metrics()).to_dicts()
    }
    shown, shadow = metrics["v3"], metrics["v4"]

    assert shown["n_pending"] == 1
    assert (shown["n_corrected"], shown["n_confirmed"], shown["n_accepted"]) == (
        1,
        1,
        3,
    )
    # For the shown version, accuracy is the acceptance rate
    assert shown["acceptance_rate"] == pytest.approx(0.8)
    assert shown["category_accuracy"] == pytest.approx(0.8)

    # The shadow model is scored against the final labels, and has no label states
    assert shadow["n"] == 3
    assert shadow["category_accuracy"] == pytest.approx(2 / 3)
    assert shadow["n_pending"] is None
    assert shadow["n_predictions"] == 4
    assert shadow["n_labeled"] == 3

    # Only rows a user labeled, to avoid counting silence as agreement
    explicit = await triage.evaluation().corrections_only().metrics()
    assert dict(zip(explicit["model_version"], explicit["n"])) == {"v3": 2, "v4": 2}

    by_state = await triage.evaluation().for_versions("v3").metrics(by="label_state")
    assert dict(zip(by_state["label_state"], by_state["category_accuracy"])) == {
        "accepted": 1.0,
        "confirmed": 1.0,
        "corrected": 0.0,
    }


@pytest.mark.asyncio
async def test_corrections_training_data() -> None:
    triage = (await triage_store()).model(TicketCategory)

    data = (await triage.training_data().to_polars()).sort("ticket_id", "category")
    assert data.select("ticket_id", "subject", "category", "label_state").rows() == [
        (1, "a", "billing", "accepted"),
        (2, "b", "account", "corrected"),
        (3, "c", "bug", "confirmed"),
        (5, "e", "account", "accepted"),
        (5, "e", "billing", "accepted"),
    ]
    assert not any(column.startswith("__") for column in data.columns)

    explicit = await triage.training_data().corrections_only().to_polars()
    assert sorted(explicit["ticket_id"].to_list()) == [2, 3]

    human = await triage.training_data().created_by("human").to_polars()
    assert sorted(human["ticket_id"].to_list()) == [2, 3]


@pytest.mark.asyncio
async def test_corrections_need_shown_with_multiple_versions() -> None:
    unshown = (await triage_store()).model(UnshownTicketCategory)
    with pytest.raises(ValueError, match="Add a `Shown\\(\\)` field"):
        await unshown.evaluation().to_polars()


def test_corrections_checks() -> None:
    assert check(TicketCategory, UnshownTicketCategory) == []

    @table(source=InMemorySource.empty())
    class TimelessChange(BaseModel):
        ticket_id: Annotated[int, EntityKey()]
        category: str
        priority: float

    @model(inputs=[col(Ticket).subject])
    class BadCorrections(BaseModel):
        ticket_id: Annotated[int, EntityKey(), References(col(Ticket).id)]
        category: Annotated[
            str, Classification(col(TimelessChange).category), Corrections()
        ]
        priority: Annotated[float, Regression(col(TimelessChange).priority)]
        note: Annotated[str, Corrections()]
        shown: Annotated[str, Shown()]

    messages = [str(issue) for issue in check(BadCorrections)]
    expected = [
        "A Shown field must be a bool",
        "needs a Regression or Classification target",
        "Either every target or no target can be corrections",
        "need a PredictedAt field",
        "needs an EventTimestamp",
    ]
    for text in expected:
        assert any(text in message for message in messages), (text, messages)


# ---------------------------------------------------------------------------
# Latency and cost
# ---------------------------------------------------------------------------


@model(inputs=[col(Ticket).subject], output_source=InMemorySource.empty())
class TicketSummary(BaseModel):
    ticket_id: Annotated[int, EntityKey(), References(col(Ticket).id)]
    summary: str
    latency_ms: Annotated[float, Latency()]
    total_latency_s: Annotated[float, Latency(unit="s", scope="total")]
    cost_usd: Annotated[Optional[float], Cost(per_call=0.01)]
    model_version: Annotated[str, ModelVersion()]
    predicted_at: Annotated[datetime, PredictedAt()]


async def summarize(features: pl.DataFrame) -> pl.DataFrame:
    import asyncio

    await asyncio.sleep(0.02)
    record_cost(0.03)  # e.g. from an LLM response's token usage
    return pl.DataFrame(
        {"summary": [f"About {subject}" for subject in features["subject"]]}
    )


@pytest.mark.asyncio
async def test_latency_and_cost_are_added_when_predicting() -> None:
    contract_store = ContractStore.with_contracts(Ticket, TicketSummary)
    summaries = contract_store.model(TicketSummary)

    one = await summaries.predict_one(
        {"ticket_id": 1}, using=summarize, version="llm-1"
    )
    assert one.latency_ms >= 20
    assert one.total_latency_s >= one.latency_ms / 1000
    assert one.cost_usd == pytest.approx(0.04)

    # Batches spread the per call and recorded costs over the rows
    batch = await summaries.predict(
        {"ticket_id": [1, 2, 3, 4]}, using=summarize, version="llm-1"
    ).store()
    assert batch["cost_usd"].to_list() == pytest.approx([0.01] * 4)
    assert batch["latency_ms"].n_unique() == 1

    # Values returned by the model win
    def with_own_cost(features: pl.DataFrame) -> pl.DataFrame:
        return pl.DataFrame(
            {"summary": ["x"] * features.height, "cost_usd": [1.0] * features.height}
        )

    own = await summaries.predict(
        {"ticket_id": [1]}, using=with_own_cost, version="own"
    ).store()
    assert own["cost_usd"].to_list() == [1.0]


@pytest.mark.asyncio
async def test_latency_and_cost_in_evaluation() -> None:
    contract_store = ContractStore.with_contracts(
        Ticket, CategoryChange, TicketCategoryWithUsage
    )
    triage = contract_store.model(TicketCategoryWithUsage)

    def classify(features: pl.DataFrame) -> list[str]:
        record_cost(0.02)
        return ["bug"] * features.height

    await triage.predict({"ticket_id": [2, 3]}, using=classify, version="llm-1").store()

    metrics = await triage.evaluation(prediction_before_truth=False).metrics()
    row = metrics.to_dicts()[0]
    assert row["n_predictions"] == 2
    assert row["cost_usd_total"] == pytest.approx(0.02)
    assert row["cost_usd_mean"] == pytest.approx(0.01)
    assert row["latency_ms_p95"] >= 0
    assert "latency_ms_p50" in metrics.columns


@model(inputs=[col(Ticket).subject], output_source=InMemorySource.empty())
class TicketCategoryWithUsage(BaseModel):
    ticket_id: Annotated[int, EntityKey(), References(col(Ticket).id)]
    category: Annotated[str, Classification(col(CategoryChange).category)]
    latency_ms: Annotated[float, Latency()]
    cost_usd: Annotated[Optional[float], Cost()]
    model_version: Annotated[str, ModelVersion()]
    predicted_at: Annotated[datetime, PredictedAt()]


def test_usage_checks() -> None:
    assert check(TicketSummary, TicketCategoryWithUsage) == []

    @model(inputs=[col(Ticket).subject])
    class BadUsage(BaseModel):
        ticket_id: Annotated[int, EntityKey(), References(col(Ticket).id)]
        latency: Annotated[str, Latency()]
        cost: Annotated[float, Cost()]

    issues = {issue.field: issue for issue in check(BadUsage)}
    assert "must be a float" in issues["latency"].message
    assert issues["cost"].severity == "warning"
