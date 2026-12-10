"""
Reads pydantic and SQLModel classes into a neutral `FieldSpec` description.
"""

from __future__ import annotations

import enum
import types
import uuid
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any, Literal, TypeVar, Union, get_args, get_origin

from aligned.contracts import markers as m

M = TypeVar("M")


@dataclass
class Bounds:
    lower: float | None = None
    lower_inclusive: bool = True
    upper: float | None = None
    upper_inclusive: bool = True

    def int_range(self) -> tuple[int | None, int | None]:
        "The inclusive integer range described by the bounds."
        import math

        lower = None
        upper = None
        if self.lower is not None:
            lower = math.ceil(self.lower)
            if not self.lower_inclusive and lower == self.lower:
                lower += 1
        if self.upper is not None:
            upper = math.floor(self.upper)
            if not self.upper_inclusive and upper == self.upper:
                upper -= 1
        return lower, upper


@dataclass
class FieldSpec:
    name: str
    annotation: Any
    "The field type, without `Optional` and `Annotated`"

    is_optional: bool
    markers: list[Any] = field(default_factory=list)
    "Aligned markers and feature factories found in `Annotated`"

    description: str | None = None
    bounds: Bounds = field(default_factory=Bounds)
    min_length: int | None = None
    max_length: int | None = None
    pattern: str | None = None
    primary_key: bool = False
    default: Any = None
    has_default: bool = False

    def marker(self, marker_type: type[M]) -> M | None:
        for marker in self.markers:
            if isinstance(marker, marker_type):
                return marker
        return None

    def require(self, marker_type: type[M]) -> M:
        found = self.marker(marker_type)
        if found is None:
            raise ValueError(f"'{self.name}' has no {marker_type.__name__} marker")
        return found

    def has(self, marker_type: type) -> bool:
        return self.marker(marker_type) is not None


def _unwrap_optional(annotation: Any) -> tuple[Any, bool]:
    origin = get_origin(annotation)
    if origin is Union or (hasattr(types, "UnionType") and origin is types.UnionType):
        args = [arg for arg in get_args(annotation) if arg is not type(None)]
        is_optional = len(args) != len(get_args(annotation))
        if len(args) == 1:
            return args[0], is_optional
        return Union[tuple(args)], is_optional  # type: ignore
    return annotation, False


def _is_aligned_marker(value: Any) -> bool:
    from aligned.compiler.feature_factory import FeatureFactory

    return isinstance(value, (m.Marker, FeatureFactory))


def _read_metadata(spec: FieldSpec, metadata: list[Any]) -> None:
    import annotated_types as at

    for item in metadata:
        if _is_aligned_marker(item):
            spec.markers.append(item)
        elif isinstance(item, at.Ge):
            spec.bounds.lower, spec.bounds.lower_inclusive = float(item.ge), True  # type: ignore
        elif isinstance(item, at.Gt):
            spec.bounds.lower, spec.bounds.lower_inclusive = float(item.gt), False  # type: ignore
        elif isinstance(item, at.Le):
            spec.bounds.upper, spec.bounds.upper_inclusive = float(item.le), True  # type: ignore
        elif isinstance(item, at.Lt):
            spec.bounds.upper, spec.bounds.upper_inclusive = float(item.lt), False  # type: ignore
        elif isinstance(item, at.MinLen):
            spec.min_length = item.min_length
        elif isinstance(item, at.MaxLen):
            spec.max_length = item.max_length
        elif getattr(item, "pattern", None) is not None and isinstance(
            getattr(item, "pattern"), str
        ):
            spec.pattern = getattr(item, "pattern")

        if getattr(item, "primary_key", None) is True:
            spec.primary_key = True


def fields_of(contract: type) -> list[FieldSpec]:
    """
    Reads every field of a pydantic `BaseModel` or `SQLModel` class.
    """
    from pydantic import BaseModel

    if not (isinstance(contract, type) and issubclass(contract, BaseModel)):
        raise TypeError(
            f"Expected a pydantic BaseModel or SQLModel class, but got {contract!r}"
        )

    if not getattr(contract, "__pydantic_complete__", True):
        contract.model_rebuild()

    specs: list[FieldSpec] = []
    for name, info in contract.model_fields.items():
        annotation, is_optional = _unwrap_optional(info.annotation)

        spec = FieldSpec(
            name=name,
            annotation=annotation,
            is_optional=is_optional,
            description=info.description,
        )
        _read_metadata(spec, list(info.metadata))

        if getattr(info, "primary_key", None) is True:
            spec.primary_key = True

        if not info.is_required():
            spec.has_default = True
            spec.default = info.get_default(call_default_factory=True)

        specs.append(spec)

    return specs


# ---------------------------------------------------------------------------
# Data type inference
# ---------------------------------------------------------------------------


def narrowest_int_dtype(lower: int | None, upper: int | None) -> str:
    """
    The smallest integer type that can represent the inclusive range.

    Only narrows when both bounds are known, as a single bound says little about the range,
    and unsigned types are not supported by many SQL databases.
    """
    if lower is None or upper is None:
        return "int64"

    if lower >= 0:
        for bits in (8, 16, 32, 64):
            if upper <= 2**bits - 1:
                return f"uint{bits}"
        return "int64"

    for bits in (8, 16, 32, 64):
        if lower >= -(2 ** (bits - 1)) and upper <= 2 ** (bits - 1) - 1:
            return f"int{bits}"
    return "int64"


def literal_values(annotation: Any) -> list[Any] | None:
    if get_origin(annotation) is Literal:
        return list(get_args(annotation))
    if isinstance(annotation, type) and issubclass(annotation, enum.Enum):
        return [member.value for member in annotation]
    return None


def infer_dtype_name(spec: FieldSpec) -> str:
    """
    Infers the aligned `FeatureType` name of a field.

    Explicit `Dtype` markers win over the inferred type.
    """
    vector = spec.marker(m.Vector)
    if vector is not None:
        return f"embedding-{vector.size}"

    explicit = spec.marker(m.Dtype)
    if explicit is not None:
        return explicit.name

    annotation = spec.annotation

    values = literal_values(annotation)
    if values is not None:
        if all(isinstance(value, bool) for value in values):
            return "bool"
        if all(isinstance(value, int) for value in values):
            return narrowest_int_dtype(min(values), max(values))
        return "string"

    if annotation is bool:
        return "bool"
    if annotation is int:
        lower, upper = spec.bounds.int_range()
        return narrowest_int_dtype(lower, upper)
    if annotation is float:
        return "float64"
    if annotation is str:
        return "string"
    if annotation is datetime:
        return "datetime"
    if annotation is date:
        return "date"
    if annotation is timedelta:
        return "timedelta"
    if annotation is uuid.UUID:
        return "uuid"
    if annotation is bytes:
        return "binary"

    from aligned.schemas.feature import FeatureType

    inferred = FeatureType.from_type(annotation)
    if inferred is not None:
        return inferred.name
    return "json"
