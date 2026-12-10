"""
Compiles pydantic / SQLModel contracts into the existing aligned contracts.

Each field becomes the matching `FeatureFactory`, and the generated class is passed through the
existing `feature_view` and `model_contract` decorators. All compile, retrieval and validation
logic is therefore shared with the original API.
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any

from aligned.contracts import markers as m
from aligned.contracts.col import ColumnRef, as_column_ref
from aligned.contracts.introspect import FieldSpec, infer_dtype_name, literal_values
from aligned.schemas.feature import FeatureType, StaticFeatureTags

if TYPE_CHECKING:
    from aligned.compiler.feature_factory import FeatureFactory
    from aligned.compiler.model import ModelContractWrapper
    from aligned.contracts.decorators import ContractMeta
    from aligned.feature_view.feature_view import FeatureViewWrapper


class ProvenanceTags:
    is_created_by = "is_created_by"
    is_verified_by = "is_verified_by"
    is_verified_at = "is_verified_at"


def _factory_for_dtype(dtype_name: str, spec: FieldSpec) -> FeatureFactory:
    from aligned.compiler import feature_factory as ff

    if dtype_name == "date":
        return ff.Date()
    if dtype_name == "datetime":
        return ff.Timestamp(time_zone="UTC")
    if dtype_name == "timedelta":
        return ff.Int64()
    if dtype_name.startswith("struct"):
        return ff.Json()
    if dtype_name.startswith("embedding-"):
        return ff.Embedding(embedding_size=int(dtype_name.split("-", 1)[1]))
    return FeatureType(name=dtype_name).feature_factory


def base_factory(spec: FieldSpec) -> FeatureFactory:
    "The feature factory of a field, without any targets."
    from aligned.compiler import feature_factory as ff
    from aligned.schemas.constraint_types import ReferencingColumn
    from aligned.schemas.constraints import (
        LowerBound,
        LowerBoundInclusive,
        MaxLength,
        MinLength,
        Regex,
        UpperBound,
        UpperBoundInclusive,
    )
    from aligned.schemas.literal_value import LiteralValue

    explicit = [
        marker for marker in spec.markers if isinstance(marker, ff.FeatureFactory)
    ]
    event_marker = spec.marker(m.EventTimestamp)

    factory: ff.FeatureFactory
    if explicit:
        factory = copy.deepcopy(explicit[0])
    elif event_marker is not None:
        factory = ff.EventTimestamp(ttl=event_marker.ttl, time_zone="UTC")
    else:
        factory = _factory_for_dtype(infer_dtype_name(spec), spec)

    values = literal_values(spec.annotation)
    if values is not None and isinstance(factory, ff.String):
        factory = factory.accepted_values([str(value) for value in values])

    bounds = spec.bounds
    if bounds.lower is not None:
        factory._add_constraint(
            LowerBoundInclusive(bounds.lower)
            if bounds.lower_inclusive
            else LowerBound(bounds.lower)
        )
    if bounds.upper is not None:
        factory._add_constraint(
            UpperBoundInclusive(bounds.upper)
            if bounds.upper_inclusive
            else UpperBound(bounds.upper)
        )
    if spec.min_length is not None:
        factory._add_constraint(MinLength(spec.min_length))
    if spec.max_length is not None:
        factory._add_constraint(MaxLength(spec.max_length))
    if spec.pattern is not None:
        factory._add_constraint(Regex(spec.pattern))

    if spec.is_optional:
        factory = factory.is_optional()
    elif spec.has_default and spec.default is not None:
        try:
            factory._default_value = LiteralValue.from_value(spec.default)
        except Exception:  # noqa: BLE001 - complex defaults can not be represented
            pass

    if spec.description:
        factory = factory.description(spec.description)

    reference = spec.marker(m.References)
    if reference is not None:
        ref = as_column_ref(reference.column)
        factory._add_constraint(ReferencingColumn(ref.feature_reference()))

    if spec.has(m.EntityKey):
        factory = factory.with_tag(StaticFeatureTags.is_entity)
    if spec.has(m.CreatedBy):
        factory = factory.with_tag(ProvenanceTags.is_created_by)
    if spec.has(m.VerifiedBy):
        factory = factory.with_tag(ProvenanceTags.is_verified_by)
    if spec.has(m.VerifiedAt):
        factory = factory.with_tag(ProvenanceTags.is_verified_at)
    if spec.has(m.UpdatedAt):
        factory = factory.with_tag(StaticFeatureTags.is_freshness)

    if spec.has(m.ModelVersion):
        factory = ff.ModelVersion(factory).with_tag(StaticFeatureTags.is_model_version)
        if spec.description:
            factory._description = spec.description

    return factory


def _resolve_entities(meta: ContractMeta, factories: dict[str, Any]) -> None:
    "Tags the primary keys as entities when no field has an explicit `EntityKey` marker."
    entity_names = {spec.name for spec in meta.entity_fields}
    for name in entity_names:
        factory = factories[name]
        factories[name] = factory.with_tag(StaticFeatureTags.is_entity)


def build_view_wrapper(meta: ContractMeta) -> FeatureViewWrapper:
    from aligned.feature_view.feature_view import feature_view

    factories: dict[str, Any] = {spec.name: base_factory(spec) for spec in meta.fields}
    _resolve_entities(meta, factories)
    _add_vector_indexes(meta, factories)
    _ = meta.event_timestamp_field  # Validates that there is at most one

    generated = type(meta.contract.__name__, (), dict(factories))
    generated.__doc__ = meta.description

    return feature_view(
        source=meta.source,
        name=meta.name,
        description=meta.description,
        contacts=meta.contacts,  # type: ignore
        tags=meta.tags,
        acceptable_freshness=meta.acceptable_freshness,
        unacceptable_freshness=meta.unacceptable_freshness,
    )(generated)


def indexed_metadata_names(meta: ContractMeta, indexed: m.Indexed) -> list[str]:
    "The field names of an index's metadata columns. Raises when they are not in the same contract."
    names: list[str] = []
    for column in indexed.metadata:
        if isinstance(column, str):
            name = column
        else:
            ref = as_column_ref(column)
            if ref.contract is not meta.contract:
                raise ValueError(
                    f"Index metadata must be columns of '{meta.contract.__name__}', got {ref}"
                )
            name = ref.column
        if name not in {spec.name for spec in meta.fields}:
            raise ValueError(
                f"Unknown index metadata column '{name}' in '{meta.contract.__name__}'"
            )
        names.append(name)
    return names


def _add_vector_indexes(meta: ContractMeta, factories: dict[str, Any]) -> None:
    from aligned.compiler import feature_factory as ff

    for spec in meta.fields_with(m.Indexed):
        indexed = spec.require(m.Indexed)
        factory = factories[spec.name]
        if not isinstance(factory, ff.Embedding):
            raise ValueError(
                f"'{meta.contract.__name__}.{spec.name}' is Indexed, but is not a Vector. "
                "Add a `Vector(size)` marker."
            )
        metadata = [factories[name] for name in indexed_metadata_names(meta, indexed)]
        factory.indexed(indexed.storage, metadata=metadata)


def target_factory(ref: ColumnRef[Any]) -> FeatureFactory:
    "The feature factory of a referenced column, with its location set."
    from aligned.contracts.decorators import require_meta

    target_meta = require_meta(ref.contract)
    instance = target_meta.wrapper()()
    factory = getattr(instance, ref.column, None)
    if factory is None:
        raise ValueError(f"Unable to find the column {ref}")
    return factory


def input_references(meta: ContractMeta) -> dict[str, list[Any]]:
    "The input features of a model, where whole tables are expanded to all their non entity columns."
    from aligned.contracts.decorators import aligned_meta

    versions: dict[str, list[Any]] = {}
    for version, refs in meta.inputs.items():
        resolved: list[Any] = []
        for ref in refs:
            other = aligned_meta(ref)
            if other is not None:
                entity_names = {spec.name for spec in other.entity_fields}
                event = other.event_timestamp_field
                for spec in other.fields:
                    if spec.name in entity_names or (
                        event is not None and spec.name == event.name
                    ):
                        continue
                    resolved.append(ColumnRef(other.contract, spec.name))
            else:
                resolved.append(ref)
        versions[version] = resolved
    return versions


def build_model_wrapper(meta: ContractMeta) -> ModelContractWrapper:
    from aligned.compiler import feature_factory as ff
    from aligned.compiler.model import FeatureInputVersions, model_contract
    from aligned.exposed_model.interface import ExposedModel

    indexed = meta.fields_with(m.Indexed)
    if indexed:
        raise ValueError(
            f"'{meta.contract.__name__}.{indexed[0].name}' is Indexed, but vector indexes are only "
            "supported on @table contracts, not on model outputs."
        )

    factories: dict[str, Any] = {}
    classification_by_target: dict[ColumnRef[Any], Any] = {}
    rec_items = meta.fields_with(m.RecItem)

    # Regular fields and classification targets first, as probabilities depend on them
    for spec in meta.fields:
        factory = base_factory(spec)

        if spec.has(m.PredictedAt):
            factory = ff.EventTimestamp(time_zone="UTC")
            if spec.description:
                factory._description = spec.description

        regression = spec.marker(m.Regression)
        classification = spec.marker(m.Classification)

        if regression is not None:
            factory = ff.RegressionLabel(
                target_factory(as_column_ref(regression.target))
            )
        elif classification is not None:
            target = as_column_ref(classification.target)
            ground_truth = target_factory(target)
            if not isinstance(ground_truth, ff.CanBeClassificationLabel):
                raise ValueError(
                    f"{target} with type {ground_truth.dtype.name} can not be a classification target."
                )
            factory = ground_truth.as_classification_label()
            if spec.description:
                factory._description = spec.description
            classification_by_target[target] = factory

        rec = spec.marker(m.RecScore) or spec.marker(m.RecRank)
        if rec is not None:
            if not rec_items:
                raise ValueError(
                    f"'{meta.contract.__name__}.{spec.name}' is a recommendation output, "
                    "but no field is marked with RecItem(...)."
                )
            item_ref = as_column_ref(rec_items[0].require(m.RecItem).item)
            from aligned.contracts.decorators import require_meta

            relevance_contract = (
                as_column_ref(rec.relevance).contract
                if rec.relevance is not None
                else item_ref.contract
            )
            selected: Any = require_meta(relevance_contract).wrapper()
            rec_factory: Any = factory
            if isinstance(rec, m.RecScore):
                factory = rec_factory.is_recommendation_score(
                    selected, item_id=item_ref, top_k=rec.top_k
                )
            else:
                factory = rec_factory.is_recommendation_rank(
                    selected, item_id=item_ref, top_k=rec.top_k
                )

        factories[spec.name] = factory

    for spec in meta.fields:
        probability = spec.marker(m.ProbabilityOf)
        if probability is None:
            continue
        target = as_column_ref(probability.target)
        label = classification_by_target.get(target)
        if label is None:
            raise ValueError(
                f"'{meta.contract.__name__}.{spec.name}' is a ProbabilityOf({target}), "
                f"which needs a Classification({target}) field in the same output."
            )
        factories[spec.name] = ff.TargetProbability(
            probability.value, label, dtype=FeatureType(name=infer_dtype_name(spec))
        )

    _resolve_entities(meta, factories)

    generated = type(meta.contract.__name__, (), dict(factories))
    generated.__doc__ = meta.description

    exposed_model = (
        meta.default_model if isinstance(meta.default_model, ExposedModel) else None
    )

    return model_contract(
        input_features=FeatureInputVersions(
            default_version=meta.default_inputs or "default",
            versions=input_references(meta),  # type: ignore
        ),
        name=meta.name,
        description=meta.description,
        contacts=meta.contacts,
        tags=meta.tags,
        output_source=meta.source,
        exposed_model=exposed_model,
        acceptable_freshness=meta.acceptable_freshness,
        unacceptable_freshness=meta.unacceptable_freshness,
    )(generated)
