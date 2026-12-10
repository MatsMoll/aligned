from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Generic, TypeVar, cast

from aligned.schemas.feature import (
    FeatureLocation,
    FeatureReference,
    FeatureReferencable,
)

T = TypeVar("T")


@dataclass(frozen=True)
class ColumnRef(FeatureReferencable, Generic[T]):
    """
    A reference to a column in a contract, created with `col(Contract).column`.

    The contract's name is resolved lazily, so a reference can be created before
    the referenced contract has been decorated.
    """

    contract: type
    column: str

    @property
    def location(self) -> FeatureLocation:
        from aligned.contracts.decorators import aligned_meta

        meta = aligned_meta(self.contract)
        if meta is None:
            raise ValueError(
                f"'{self.contract.__name__}' is not an aligned contract. "
                "Decorate it with @aligned.contracts.table(...) or @aligned.contracts.model(...)."
            )
        return meta.location

    def feature_reference(self) -> FeatureReference:
        return FeatureReference(self.column, self.location)

    def __str__(self) -> str:
        return f"{self.contract.__name__}.{self.column}"

    def __repr__(self) -> str:
        return f"col({self.contract.__name__}).{self.column}"


def model_field_names(contract: type) -> set[str] | None:
    fields = getattr(contract, "model_fields", None)
    if isinstance(fields, dict) and fields:
        return set(fields.keys())
    return None


class _ColumnProxy:
    __slots__ = ("_contract",)

    def __init__(self, contract: type) -> None:
        object.__setattr__(self, "_contract", contract)

    def __getattr__(self, name: str) -> ColumnRef[Any]:
        contract = object.__getattribute__(self, "_contract")
        if name.startswith("__"):
            raise AttributeError(name)

        names = model_field_names(contract)
        if names is not None and name not in names:
            raise AttributeError(
                f"'{contract.__name__}' has no field named '{name}'. Available fields: {sorted(names)}"
            )
        return ColumnRef(contract, name)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("Column proxies are read only")

    def __repr__(self) -> str:
        return f"col({object.__getattribute__(self, '_contract').__name__})"


def col(contract: type[T]) -> T:
    """
    Creates type-safe column references to a pydantic or SQLModel contract.

    The return value is typed as an instance of the contract, so a type checker
    validates the column names and infers the column types.
    At runtime each attribute returns a `ColumnRef`.

    ```python
    Regression(col(Trip).duration_s)       # ok
    Regression(col(Trip).duraton_s)        # flagged by pyright / mypy
    ```
    """
    return cast(T, _ColumnProxy(contract))


def as_column_ref(value: Any) -> ColumnRef[Any]:
    if isinstance(value, ColumnRef):
        return value
    raise TypeError(
        f"Expected a column reference created with `col(Contract).column`, but got {value!r}"
    )
