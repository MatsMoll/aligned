"""
Checks that can not be done by a type checker, e.g. that the prediction and the ground truth
have compatible data types, and that the model can be joined with its input and ground truth tables.

```python
from aligned.contracts import assert_valid

def test_contracts():
    assert_valid(Trip, EtaPrediction)
```

Or from the command line with `aligned check my_project.contracts`.
"""

from __future__ import annotations

from collections import abc
from dataclasses import dataclass
from typing import Any, Iterable, Literal, Sequence, get_args, get_origin

from aligned.contracts import markers as m
from aligned.contracts.col import ColumnRef, as_column_ref, model_field_names
from aligned.contracts.decorators import ContractMeta, aligned_meta
from aligned.contracts.compile import indexed_metadata_names
from aligned.contracts.introspect import FieldSpec, infer_dtype_name


@dataclass(frozen=True)
class ContractIssue:
    contract: str
    field: str | None
    message: str
    severity: Literal["error", "warning"] = "error"

    def __str__(self) -> str:
        location = (
            self.contract if self.field is None else f"{self.contract}.{self.field}"
        )
        return f"[{self.severity}] {location}: {self.message}"


class ContractValidationError(ValueError):
    def __init__(self, issues: list[ContractIssue]) -> None:
        self.issues = issues
        super().__init__(
            "Invalid contracts:\n" + "\n".join(f"  {issue}" for issue in issues)
        )


def _dtype_group(dtype_name: str) -> str:
    if "int" in dtype_name or dtype_name.startswith("float") or dtype_name == "double":
        return "numeric"
    if dtype_name.startswith("datetime") or dtype_name == "date":
        return "datetime"
    if dtype_name in ("string", "uuid"):
        return "string"
    return dtype_name


class _Checker:
    def __init__(self) -> None:
        self.issues: list[ContractIssue] = []

    def error(self, meta: ContractMeta, field: str | None, message: str) -> None:
        self.issues.append(ContractIssue(meta.contract.__name__, field, message))

    def warn(self, meta: ContractMeta, field: str | None, message: str) -> None:
        self.issues.append(
            ContractIssue(meta.contract.__name__, field, message, "warning")
        )

    def resolve(
        self, meta: ContractMeta, field: str | None, ref: Any
    ) -> tuple[ContractMeta, str] | None:
        if not isinstance(ref, ColumnRef):
            self.error(
                meta,
                field,
                f"Expected a reference created with `col(...)`, got {ref!r}",
            )
            return None
        other = aligned_meta(ref.contract)
        if other is None:
            self.error(
                meta,
                field,
                f"References '{ref.contract.__name__}', which is not decorated with @table or @model",
            )
            return None
        names = model_field_names(ref.contract) or set()
        if ref.column not in names:
            self.error(
                meta,
                field,
                f"'{ref.contract.__name__}' has no field named '{ref.column}'",
            )
            return None
        return other, ref.column

    def check_fields(self, meta: ContractMeta) -> None:
        try:
            _ = meta.event_timestamp_field
        except ValueError as error:
            self.error(meta, None, str(error))

        for spec in meta.fields:
            bounds = spec.bounds
            if (
                bounds.lower is not None
                and bounds.upper is not None
                and bounds.lower > bounds.upper
            ):
                self.error(
                    meta,
                    spec.name,
                    f"The lower bound {bounds.lower} is above the upper bound {bounds.upper}",
                )

            self.check_vector(meta, spec)

            reference = spec.marker(m.References)
            if reference is not None:
                resolved = self.resolve(meta, spec.name, reference.column)
                if resolved:
                    other, column = resolved
                    own = _dtype_group(infer_dtype_name(spec))
                    theirs = _dtype_group(infer_dtype_name(other.field(column)))
                    if own != theirs:
                        self.error(
                            meta,
                            spec.name,
                            f"References {other.contract.__name__}.{column} of type '{theirs}', but is '{own}'",
                        )

    def check_vector(self, meta: ContractMeta, spec: FieldSpec) -> None:
        vector = spec.marker(m.Vector)
        indexed = spec.marker(m.Indexed)

        if vector is not None:
            if vector.size <= 0:
                self.error(
                    meta, spec.name, f"Vector size must be positive, got {vector.size}"
                )
            origin = get_origin(spec.annotation)
            args = get_args(spec.annotation)
            is_float_list = origin in (list, tuple, Sequence, abc.Sequence) and all(
                arg in (float, int, Ellipsis) for arg in args
            )
            if not is_float_list:
                self.error(
                    meta,
                    spec.name,
                    f"A Vector must be a list of floats, e.g. `list[float]`, got {spec.annotation}",
                )

        if indexed is None:
            return
        if vector is None:
            self.error(meta, spec.name, "Indexed fields need a `Vector(size)` marker")
        if meta.kind == "model":
            self.error(
                meta,
                spec.name,
                "Vector indexes are only supported on @table contracts, not on model outputs",
            )
        try:
            indexed_metadata_names(meta, indexed)
        except ValueError as error:
            self.error(meta, spec.name, str(error))

    def check_join(
        self, model: ContractMeta, other: ContractMeta, purpose: str
    ) -> None:
        from aligned.contracts.store import model_keys_for

        if not other.entity_fields:
            self.error(
                model,
                None,
                f"Uses '{other.contract.__name__}' as {purpose}, but it has no entity keys. "
                "Add EntityKey() or a primary key.",
            )
            return
        try:
            model_keys_for(model, other)
        except ValueError as error:
            self.error(model, None, str(error))

    def check_usage(self, meta: ContractMeta) -> None:
        for marker in (m.Latency, m.Cost):
            for spec in meta.fields_with(marker):
                if spec.annotation not in (float, int):
                    self.error(
                        meta, spec.name, f"A {marker.__name__} field must be a float"
                    )
        for spec in meta.fields_with(m.Cost):
            cost = spec.require(m.Cost)
            if not (cost.per_row or cost.per_call) and not spec.is_optional:
                self.warn(
                    meta,
                    spec.name,
                    "The cost is unknown unless the model calls `record_cost(...)` or returns it, "
                    "so make the field optional or set `per_row` / `per_call`",
                )

    def check_corrections(self, meta: ContractMeta) -> None:
        for spec in meta.fields_with(m.Shown):
            if spec.annotation is not bool:
                self.error(meta, spec.name, "A Shown field must be a bool")

        corrected = meta.fields_with(m.Corrections)
        if not corrected:
            return

        targets = [
            spec
            for spec in meta.fields
            if spec.has(m.Regression) or spec.has(m.Classification)
        ]
        for spec in corrected:
            if not (spec.has(m.Regression) or spec.has(m.Classification)):
                self.error(
                    meta,
                    spec.name,
                    "Corrections needs a Regression or Classification target on the same field",
                )
        for spec in targets:
            if not spec.has(m.Corrections):
                self.error(
                    meta,
                    spec.name,
                    "Either every target or no target can be corrections, as the corrections "
                    "decide which rows exist",
                )
        if not meta.fields_with(m.PredictedAt):
            self.error(
                meta,
                None,
                "Corrections need a PredictedAt field to match them with predictions",
            )

        tables = []
        for spec in targets:
            marker = spec.marker(m.Regression) or spec.marker(m.Classification)
            other = (
                aligned_meta(as_column_ref(marker.target).contract) if marker else None
            )
            if other is not None and not any(t is other for t in tables):
                tables.append(other)
        if len(tables) > 1:
            self.error(meta, None, "Corrected targets must use one corrections table")
        for other in tables:
            if other.event_timestamp_field is None:
                self.error(
                    meta,
                    None,
                    f"The corrections table '{other.contract.__name__}' needs an EventTimestamp",
                )

    def check_model(self, meta: ContractMeta) -> None:
        if not meta.entity_fields:
            self.error(meta, None, "A model output needs at least one entity key")
        self.check_corrections(meta)
        self.check_usage(meta)

        for version, refs in meta.inputs.items():
            for ref in refs:
                if isinstance(ref, type):
                    other = aligned_meta(ref)
                    if other is None:
                        self.error(
                            meta,
                            None,
                            f"Input version '{version}' uses an undecorated class {ref.__name__}",
                        )
                    else:
                        self.check_join(meta, other, "an input")
                    continue
                resolved = self.resolve(meta, None, ref)
                if resolved:
                    self.check_join(meta, resolved[0], "an input")

        classification_targets: dict[ColumnRef[Any], Any] = {}

        for spec in meta.fields:
            for marker_type in (m.Regression, m.Classification):
                marker = spec.marker(marker_type)
                if marker is None:
                    continue
                resolved = self.resolve(meta, spec.name, marker.target)
                if not resolved:
                    continue
                other, column = resolved
                self.check_join(meta, other, "a ground truth")

                pred_dtype = infer_dtype_name(spec)
                truth_dtype = infer_dtype_name(other.field(column))
                if marker_type is m.Regression:
                    if (
                        _dtype_group(pred_dtype) != "numeric"
                        or _dtype_group(truth_dtype) != "numeric"
                    ):
                        self.error(
                            meta,
                            spec.name,
                            f"A regression needs numeric values, but the prediction is '{pred_dtype}' "
                            f"and the ground truth {other.contract.__name__}.{column} is '{truth_dtype}'",
                        )
                else:
                    classification_targets[marker.target] = spec
                    if _dtype_group(pred_dtype) != _dtype_group(truth_dtype):
                        self.error(
                            meta,
                            spec.name,
                            f"The prediction is '{pred_dtype}', but the ground truth "
                            f"{other.contract.__name__}.{column} is '{truth_dtype}'",
                        )

        for spec in meta.fields_with(m.ProbabilityOf):
            marker = spec.require(m.ProbabilityOf)
            resolved = self.resolve(meta, spec.name, marker.target)
            if not resolved:
                continue
            if marker.target not in classification_targets:
                self.error(
                    meta,
                    spec.name,
                    f"ProbabilityOf({marker.target}) needs a Classification({marker.target}) field in the same output",
                )
            if _dtype_group(infer_dtype_name(spec)) != "numeric":
                self.error(meta, spec.name, "A probability must be numeric")
            other, column = resolved
            truth = other.field(column).annotation
            if isinstance(truth, type) and not isinstance(marker.value, truth):
                self.error(
                    meta,
                    spec.name,
                    f"The value {marker.value!r} is not of the ground truth type '{truth.__name__}'",
                )
            if spec.bounds.lower is None or spec.bounds.upper is None:
                self.warn(
                    meta,
                    spec.name,
                    "Consider adding Field(ge=0, le=1) to validate the probability",
                )

        rec_outputs = meta.fields_with(m.RecScore) + meta.fields_with(m.RecRank)
        if rec_outputs and not meta.fields_with(m.RecItem):
            self.error(
                meta,
                rec_outputs[0].name,
                "A recommendation output needs a field marked with RecItem(...)",
            )

    def check_compiles(self, meta: ContractMeta) -> None:
        try:
            meta.wrapper().compile()
        except Exception as error:  # noqa: BLE001
            self.error(meta, None, f"Unable to compile: {error}")


def check(*contracts: type) -> list[ContractIssue]:
    """
    Validates contracts, and returns every issue found.
    Referenced contracts do not need to be passed in, but are only checked when they are.
    """
    checker = _Checker()
    for contract in contracts:
        meta = aligned_meta(contract)
        if meta is None:
            checker.issues.append(
                ContractIssue(
                    getattr(contract, "__name__", repr(contract)),
                    None,
                    "Not an aligned contract",
                )
            )
            continue
        before = len([issue for issue in checker.issues if issue.severity == "error"])
        checker.check_fields(meta)
        if meta.kind == "model":
            checker.check_model(meta)
        if (
            len([issue for issue in checker.issues if issue.severity == "error"])
            == before
        ):
            checker.check_compiles(meta)
    return checker.issues


def assert_valid(*contracts: type, allow_warnings: bool = True) -> None:
    "Raises a `ContractValidationError` if any of the contracts are invalid."
    issues = [
        issue
        for issue in check(*contracts)
        if issue.severity == "error" or not allow_warnings
    ]
    if issues:
        raise ContractValidationError(issues)


def contracts_in(modules: Iterable[Any]) -> list[type]:
    "Every aligned contract defined in the modules."
    found: list[type] = []
    for module in modules:
        for value in vars(module).values():
            if aligned_meta(value) is not None and value not in found:
                found.append(value)
    return found
