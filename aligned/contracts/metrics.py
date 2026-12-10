"""
Evaluation metrics for predictions vs. ground truths.

Every function takes polars Series of equal length, where rows with a missing ground truth
have already been removed, and returns a dict of `metric name -> value`.
Values are `None` when a metric is undefined, e.g. AUC when only one class is present.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Callable, Literal, Mapping, Sequence, Union

import polars as pl

EPSILON = 1e-15


def _float(value: Any) -> float | None:
    if value is None:
        return None
    value = float(value)
    return None if math.isnan(value) else value


def regression_metrics(pred: pl.Series, truth: pl.Series) -> dict[str, float | None]:
    """
    - mae: mean absolute error
    - rmse: root mean squared error, which punishes large errors more
    - bias: mean of `pred - truth`. Positive means the model over-estimates
    - mape: mean absolute percentage error, ignoring rows where the truth is 0
    - r2: the share of the ground truth variance explained by the model
    """
    if truth.len() == 0:
        return {"mae": None, "rmse": None, "bias": None, "mape": None, "r2": None}

    pred = pred.cast(pl.Float64)
    truth = truth.cast(pl.Float64)
    error = pred - truth

    non_zero = truth != 0
    mape = (
        (error.filter(non_zero) / truth.filter(non_zero)).abs().mean()
        if non_zero.any()
        else None
    )

    total = float(((truth - truth.mean()) ** 2).sum())  # type: ignore
    r2 = 1 - float((error**2).sum()) / total if total else None

    return {
        "mae": _float(error.abs().mean()),
        "rmse": _float(math.sqrt((error**2).mean())),  # type: ignore
        "bias": _float(error.mean()),
        "mape": _float(mape),
        "r2": _float(r2),
    }


def _precision_recall_f1(
    pred: pl.Series, truth: pl.Series, positive: Any
) -> tuple[float | None, float | None, float | None]:
    predicted = pred == positive
    actual = truth == positive
    true_positives = (predicted & actual).sum()

    precision = true_positives / predicted.sum() if predicted.sum() else None
    recall = true_positives / actual.sum() if actual.sum() else None
    if precision is None or recall is None or precision + recall == 0:
        f1 = None if precision is None or recall is None else 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return precision, recall, f1


def classification_metrics(
    pred: pl.Series, truth: pl.Series
) -> dict[str, float | None]:
    """
    - accuracy: share of correct predictions. Misleading for imbalanced classes on its own
    - precision: of the rows predicted as a class, how many were correct
    - recall: of the rows of a class, how many were found
    - f1: the harmonic mean of precision and recall

    Boolean targets use `True` as the positive class.
    Other targets use the unweighted mean over all classes (macro average).
    """
    if truth.len() == 0:
        return {"accuracy": None, "precision": None, "recall": None, "f1": None}

    accuracy = _float((pred == truth).mean())

    if truth.dtype == pl.Boolean:
        precision, recall, f1 = _precision_recall_f1(pred, truth, True)
    else:
        scores = [
            _precision_recall_f1(pred, truth, label)
            for label in truth.unique().drop_nulls().to_list()
        ]

        def macro(index: int) -> float | None:
            values = [score[index] for score in scores]
            # An undefined precision means the class was never predicted, which counts as 0
            used = [value or 0.0 for value in values]
            return sum(used) / len(used) if used else None

        precision, recall, f1 = macro(0), macro(1), macro(2)

    return {
        "accuracy": accuracy,
        "precision": _float(precision),
        "recall": _float(recall),
        "f1": _float(f1),
    }


def roc_auc(probability: pl.Series, outcome: pl.Series) -> float | None:
    """
    The probability that a random positive row is scored above a random negative row.
    Computed with the Mann-Whitney U statistic, with ties counting as half.
    """
    positives = int(outcome.sum())
    negatives = outcome.len() - positives
    if positives == 0 or negatives == 0:
        return None

    ranks = probability.rank(method="average")
    positive_rank_sum = float(ranks.filter(outcome.cast(pl.Boolean)).sum())
    return _float(
        (positive_rank_sum - positives * (positives + 1) / 2) / (positives * negatives)
    )


def probability_metrics(
    probability: pl.Series, truth: pl.Series, positive_value: Any
) -> dict[str, float | None]:
    """
    - brier: mean squared error of the probability. Lower is better, 0.25 is a coin flip
    - log_loss: punishes confident wrong probabilities hard. Lower is better
    - auc: how well the probability ranks positives above negatives. 0.5 is random
    """
    if truth.len() == 0:
        return {"brier": None, "log_loss": None, "auc": None}

    p = probability.cast(pl.Float64)
    outcome = (truth == positive_value).cast(pl.Float64)
    clipped = p.clip(EPSILON, 1 - EPSILON)
    log_loss = -(outcome * clipped.log() + (1 - outcome) * (1 - clipped).log()).mean()

    return {
        "brier": _float(((p - outcome) ** 2).mean()),
        "log_loss": _float(log_loss),
        "auc": roc_auc(p, outcome),
    }


# ---------------------------------------------------------------------------
# Raw data points and custom metrics
# ---------------------------------------------------------------------------

TargetKind = Literal["regression", "classification", "probability"]


class MetricNotApplicable(Exception):
    """
    Raised when a metric does not make sense for a target, e.g. false positives for a regression.

    Custom metrics that raise this are skipped for that target.
    """


@dataclass(frozen=True)
class TargetData:
    """
    The scored data points of one prediction target, where both the prediction and
    the ground truth exist.

    `rows` contains every column in the evaluation, e.g. entity keys, the model version,
    provenance columns, and features added with `Evaluation.with_features(...)`.

    ```python
    data = await store.model(FraudPrediction).evaluation().target(col(FraudPrediction).is_fraud)
    data.false_positives()            # the rows predicted as fraud that were not
    data.confusion_matrix()
    ```
    """

    name: str
    "The output field name"

    kind: TargetKind
    rows: pl.DataFrame
    prediction_column: str
    truth_column: str
    positive: Any = None
    "The positive class. `True` for boolean classification, and the `ProbabilityOf` value for probabilities."

    threshold: float = 0.5
    "Probabilities at or above the threshold count as a positive prediction."

    @property
    def n(self) -> int:
        return self.rows.height

    @property
    def prediction(self) -> pl.Series:
        return self.rows[self.prediction_column]

    @property
    def truth(self) -> pl.Series:
        return self.rows[self.truth_column]

    @property
    def error(self) -> pl.Series:
        "`prediction - truth` for regression targets."
        self._require("regression")
        return (self.prediction.cast(pl.Float64) - self.truth.cast(pl.Float64)).alias(
            "error"
        )

    def _require(self, *kinds: TargetKind) -> None:
        if self.kind not in kinds:
            raise MetricNotApplicable(
                f"'{self.name}' is a {self.kind} target, but this needs {' or '.join(kinds)}"
            )

    def with_threshold(self, threshold: float) -> TargetData:
        "Uses a different threshold to turn probabilities into class predictions."
        self._require("probability")
        return replace(self, threshold=threshold)

    def _positive_class(self, positive: Any) -> Any:
        self._require("classification", "probability")
        used = self.positive if positive is None else positive
        if used is None:
            raise MetricNotApplicable(
                f"'{self.name}' has more than two classes. Pass `positive=` to select a class."
            )
        return used

    def predicted_positive(self, positive: Any = None) -> pl.Series:
        used = self._positive_class(positive)
        if self.kind == "probability":
            if positive is not None and positive != self.positive:
                raise MetricNotApplicable(
                    f"'{self.name}' is the probability of {self.positive!r}, not {positive!r}"
                )
            return self.prediction >= self.threshold
        return self.prediction == used

    def actual_positive(self, positive: Any = None) -> pl.Series:
        return self.truth == self._positive_class(positive)

    def true_positives(self, positive: Any = None) -> pl.DataFrame:
        "Rows predicted as the positive class that were positive."
        return self.rows.filter(
            self.predicted_positive(positive) & self.actual_positive(positive)
        )

    def false_positives(self, positive: Any = None) -> pl.DataFrame:
        "Rows predicted as the positive class that were not."
        return self.rows.filter(
            self.predicted_positive(positive) & ~self.actual_positive(positive)
        )

    def true_negatives(self, positive: Any = None) -> pl.DataFrame:
        "Rows not predicted as the positive class that were not positive."
        return self.rows.filter(
            ~self.predicted_positive(positive) & ~self.actual_positive(positive)
        )

    def false_negatives(self, positive: Any = None) -> pl.DataFrame:
        "Rows that were positive, but were not predicted as positive."
        return self.rows.filter(
            ~self.predicted_positive(positive) & self.actual_positive(positive)
        )

    def confusion_matrix(self) -> pl.DataFrame:
        "Counts per (truth, prediction) pair. Probabilities use the threshold."
        self._require("classification", "probability")
        if self.kind == "probability":
            prediction = self.predicted_positive()
            truth = self.actual_positive()
        else:
            prediction, truth = self.prediction, self.truth
        return (
            pl.DataFrame({"truth": truth, "prediction": prediction})
            .group_by(["truth", "prediction"])
            .len("count")
            .sort(["truth", "prediction"])
        )

    def largest_errors(self, n: int = 10) -> pl.DataFrame:
        "The rows with the largest absolute regression error, with an `error` column."
        return (
            self.rows.with_columns(self.error)
            .sort(pl.col("error").abs(), descending=True)
            .head(n)
        )

    def default_metrics(self) -> dict[str, float | None]:
        if self.kind == "regression":
            return regression_metrics(self.prediction, self.truth)
        if self.kind == "classification":
            return classification_metrics(self.prediction, self.truth)
        return probability_metrics(self.prediction, self.truth, self.positive)


MetricValue = Union[float, int, None, Mapping[str, Union[float, int, None]]]
MetricFunction = Callable[[TargetData], MetricValue]


@dataclass(frozen=True)
class Metric:
    """
    A custom metric, computed for every target it applies to.

    Returning a dict creates one column per key, named `<target>_<metric>_<key>`.
    Raise `MetricNotApplicable` (or use a `TargetData` method that does) to skip a target.
    """

    name: str
    function: MetricFunction
    targets: tuple[str, ...] | None = None
    "Output field names to compute the metric for. Defaults to every applicable target."

    kinds: tuple[TargetKind, ...] | None = None
    "Target kinds to compute the metric for. Defaults to every kind."

    def applies_to(self, data: TargetData) -> bool:
        if self.targets is not None and data.name not in self.targets:
            return False
        if self.kinds is not None and data.kind not in self.kinds:
            return False
        return True

    def compute(self, data: TargetData) -> dict[str, float | int | None]:
        if not self.applies_to(data):
            return {}
        try:
            value = self.function(data)
        except MetricNotApplicable:
            return {}
        if isinstance(value, Mapping):
            return {f"{self.name}_{key}": item for key, item in value.items()}
        return {self.name: value}


def _target_name(target: Any) -> str:
    if isinstance(target, str):
        return target
    column = getattr(target, "column", None)
    if isinstance(column, str):
        return column
    raise TypeError(f"Expected a field name or `col(Output).field`, got {target!r}")


def metric(
    name: str | None = None,
    *,
    target: Any | Sequence[Any] | None = None,
    kinds: Sequence[TargetKind] | None = None,
) -> Callable[[MetricFunction], Metric]:
    """
    Defines a custom metric from a function that receives the `TargetData` of a target.

    ```python
    @metric(kinds=["classification", "probability"])
    def false_positive_cost(data: TargetData) -> float:
        return data.false_positives().height * 25.0

    @metric(target=col(EtaPrediction).duration_s)
    def p90_abs_error(data: TargetData) -> float:
        return data.error.abs().quantile(0.9)

    await store.model(FraudPrediction).evaluation().metrics(custom=[false_positive_cost])
    ```

    Args:
        name: The metric name. Defaults to the function name.
        target: Output fields to compute the metric for, as names or `col(Output).field`.
        kinds: Target kinds to compute the metric for.
    """

    def decorator(function: MetricFunction) -> Metric:
        targets = None
        if target is not None:
            values = target if isinstance(target, (list, tuple)) else [target]
            targets = tuple(_target_name(value) for value in values)
        return Metric(
            name=name or getattr(function, "__name__", "metric"),
            function=function,
            targets=targets,
            kinds=tuple(kinds) if kinds is not None else None,
        )

    return decorator


def as_metrics(
    custom: Sequence[Metric | MetricFunction] | Mapping[str, MetricFunction] | None,
) -> list[Metric]:
    "Normalizes the different ways of passing custom metrics."
    if custom is None:
        return []
    if isinstance(custom, Mapping):
        return [Metric(name, function) for name, function in custom.items()]
    result = []
    for item in custom:
        if isinstance(item, Metric):
            result.append(item)
        else:
            result.append(Metric(getattr(item, "__name__", "metric"), item))
    return result
