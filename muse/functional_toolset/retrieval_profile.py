"""Structured semantic retrieval profiles derived from Operation IR patterns."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import re
from typing import Any, Iterable, Sequence


@dataclass(frozen=True)
class RetrievalConstraint:
    operation: str
    field: str = ""
    description: str = ""


@dataclass(frozen=True)
class RetrievalProfile:
    tool_type: str
    intent: str
    apps: tuple[str, ...] = ()
    entities: tuple[str, ...] = ()
    required_inputs: tuple[str, ...] = ()
    constraints: tuple[RetrievalConstraint, ...] = ()
    output: str = "result"
    side_effect: str = "none"
    preconditions: tuple[str, ...] = ()
    positive_anchors: tuple[str, ...] = ()
    negative_constraints: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CoverageResult:
    source_count: int
    field_coverage: float
    minimum_similarity: float | None
    mean_similarity: float | None
    validated: bool
    failure_reasons: tuple[str, ...] = ()
    covered_source_count: int = 0
    query_coverage: tuple[float, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_ENTITY_ALIASES = {
    "song": ("song", "track", "music"),
    "album": ("album",),
    "contact": ("contact", "person", "recipient", "someone"),
    "message": ("message", "text", "sms"),
    "transaction": ("transaction", "payment", "transfer"),
    "note": ("note", "memo"),
    "email": ("email", "mail"),
    "playlist": ("playlist",),
    "event": ("event", "appointment", "meeting"),
}

_IMPLEMENTATION_PARAMETER_RE = re.compile(
    r"^(?:page(?:_index)?_limit|max_pages?|pagination_limit)$"
)

_LOCAL_IMPLEMENTATION_ENTITIES = {
    "account",
    "account_password",
    "data",
    "item",
    "items",
    "p",
    "result",
}


def _signature_parts(pattern: Any) -> list[tuple[str, tuple[Any, ...], tuple[Any, ...]]]:
    return [tuple(part) for part in getattr(pattern, "canonical_signature", ())]


def _infer_apps(api_names: Iterable[str]) -> tuple[str, ...]:
    apps = []
    for name in api_names:
        parts = str(name).split(".")
        if len(parts) > 2 and parts[0] == "apis" and parts[1] not in {"api_docs", "supervisor"}:
            apps.append(parts[1])
    return tuple(dict.fromkeys(apps))


def _infer_entities(api_names: Sequence[str], fields: Sequence[str]) -> tuple[str, ...]:
    haystack = " ".join([*api_names, *fields]).lower()
    entities = [entity for entity, aliases in _ENTITY_ALIASES.items() if any(alias in haystack for alias in aliases)]
    return tuple(dict.fromkeys(entities or ["item"]))


def _method_resource(api_names: Sequence[str]) -> str:
    """Return a stable business resource from the primary environment API."""
    support_apps = {"api_docs", "supervisor"}
    methods: list[str] = []
    for api_name in api_names:
        parts = str(api_name).split(".")
        if len(parts) < 3 or parts[0] != "apis" or parts[1] in support_apps:
            continue
        method = parts[-1].lower()
        if method in {"login", "authenticate"}:
            continue
        methods.append(method)
    if not methods:
        return ""
    method = methods[-1]
    method = re.sub(
        r"^(?:show|search|list|get|fetch|find|read)_",
        "",
        method,
    )
    return method.strip("_")


def _humanize(value: str) -> str:
    return " ".join(str(value or "").replace("_", " ").split())


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value or "").lower()).strip("_")


def _operation_fields(parts: Sequence[tuple]) -> list[tuple[str, str]]:
    values: list[tuple[str, str]] = []
    for kind, semantic_key, _dependencies in parts:
        field_name = ""
        if isinstance(semantic_key, (tuple, list)) and len(semantic_key) > 1:
            def strings(value):
                if isinstance(value, str):
                    yield value
                elif isinstance(value, (tuple, list)):
                    for child in value:
                        yield from strings(child)
            ignored = {"eq", "noteq", "lt", "lte", "gt", "gte", "task_input", "constant"}
            candidates = [
                item for item in strings(semantic_key[1:])
                if not item.startswith("apis.") and item not in ignored and not item.startswith("field:")
            ]
            field_name = candidates[-1] if candidates else ""
        values.append((str(kind), field_name))
    return values


def build_retrieval_profile(pattern: Any, api_schemas: Any = None) -> RetrievalProfile:
    """Build a factual profile from the mined graph; no API-order prose."""
    del api_schemas  # Reserved for schema-enriched entity naming.
    api_names = tuple(getattr(pattern, "api_names", ()))
    parts = _signature_parts(pattern)
    operations = _operation_fields(parts)
    fields = [field for _kind, field in operations if field]
    apps = _infer_apps(api_names)
    entities = _infer_entities(api_names, fields)
    tool_type = str(getattr(pattern, "tool_type", "analytical"))
    constraints: list[RetrievalConstraint] = []
    inputs: list[str] = []
    anchors: list[str] = []
    negative: list[str] = []
    primary_entity = entities[0]
    resource = _method_resource(api_names)
    business_object = _humanize(resource) or primary_entity

    for kind, field_name in operations:
        if kind == "filter":
            constraints.append(RetrievalConstraint("filter", field_name, f"match requested {field_name or 'value'}"))
            if field_name:
                inputs.append(field_name)
        elif kind == "argmin":
            description = "select the minimum value"
            if "release" in field_name or "date" in field_name:
                description = "select the earliest release date"
                anchors.extend(("earliest song", "oldest track", "first released song"))
            constraints.append(RetrievalConstraint("argmin", field_name, description))
        elif kind == "argmax":
            constraints.append(RetrievalConstraint("argmax", field_name, "select the maximum value"))
            anchors.extend(("highest", "largest", "most"))
        elif kind in {
            "count", "aggregate", "sort", "dedup", "paginate", "iterate",
            "container_append", "container_extend", "container_update",
        }:
            constraints.append(RetrievalConstraint(kind, field_name, kind.replace("_", " ")))

    method_names = [name.rsplit(".", 1)[-1].lower() for name in api_names]
    if any("send_message" in method or method.startswith("send_") for method in method_names):
        if "contact" not in entities:
            entities = (*entities, "contact")
        if "message" not in inputs:
            inputs.append("message")
        if "contact_name" not in inputs:
            inputs.insert(0, "contact_name")
        intent = "send one message to a contact identified by name"
        side_effect = "sends one message"
        output = "message delivery result"
        anchors.extend(("send a message", "text a contact", "message someone by name"))
        negative.extend(("does not merely look up the contact", "does not send to multiple contacts"))
    elif any(kind == "argmin" and ("release" in field or "date" in field) for kind, field in operations):
        intent = f"find the earliest released {primary_entity} by a requested {inputs[0] if inputs else 'attribute'}"
        side_effect = "none"
        output = f"one matching {primary_entity}"
        negative.extend(("does not modify the source collection", "does not search outside the stated data scope"))
    elif tool_type == "auth":
        intent = f"authenticate with {apps[0] if apps else 'an application'} using available credentials"
        side_effect = "establishes an authenticated session"
        output = "authentication result"
        anchors.extend(("log in", "authenticate", "saved credentials"))
    elif tool_type == "action":
        action = next((method for method in reversed(method_names) if method), "perform action")
        intent = _humanize(action)
        side_effect = intent
        output = "action result"
        anchors.append(intent)
    else:
        operation_kinds = {kind for kind, _field in operations}
        if "count" in operation_kinds:
            intent = f"count {business_object}"
            output = f"number of {business_object}"
            anchors.extend((f"count {business_object}", f"how many {business_object}"))
        elif "argmin" in operation_kinds:
            intent = f"find the earliest or minimum {business_object}"
            output = f"one selected {primary_entity}"
        elif "argmax" in operation_kinds:
            intent = f"find the latest or maximum {business_object}"
            output = f"one selected {primary_entity}"
        elif "paginate" in operation_kinds:
            intent = f"list all {business_object} across result pages"
            output = f"complete {business_object} collection"
            anchors.extend((f"all {business_object}", f"complete {business_object}"))
        elif "filter" in operation_kinds:
            requested = inputs[0] if inputs else "requested criteria"
            intent = f"list {business_object} matching a requested {requested}"
            output = f"matching {business_object}"
        else:
            intent = f"list {business_object}"
            output = business_object
        side_effect = "none"
        negative.append("does not create, update, send, or delete data")
        if "message" in entities:
            negative.append("does not send a message")

    if apps:
        anchors.extend(apps)
    anchors.extend(entities)
    return RetrievalProfile(
        tool_type=tool_type,
        intent=intent,
        apps=apps,
        entities=tuple(dict.fromkeys(entities)),
        required_inputs=tuple(dict.fromkeys(inputs)),
        constraints=tuple(constraints),
        output=output,
        side_effect=side_effect,
        preconditions=(f"data is available from the user's {apps[0]} library",) if apps == ("spotify",) else (),
        positive_anchors=tuple(dict.fromkeys(anchors)),
        negative_constraints=tuple(dict.fromkeys(negative)),
    )


def finalize_retrieval_profile(
    profile: RetrievalProfile,
    *,
    parameters: Sequence[str],
) -> RetrievalProfile:
    """Align retrieval semantics with the emitted Tool function signature."""
    normalized_parameters = tuple(dict.fromkeys(
        str(value).strip()
        for value in parameters
        if str(value).strip()
        and not _IMPLEMENTATION_PARAMETER_RE.match(str(value).strip().lower())
    ))
    entities = tuple(
        value
        for value in profile.entities
        if value.lower() not in _LOCAL_IMPLEMENTATION_ENTITIES
    )
    anchors = tuple(
        value
        for value in profile.positive_anchors
        if value.lower() not in _LOCAL_IMPLEMENTATION_ENTITIES
    )
    preconditions = profile.preconditions
    if profile.tool_type == "auth" and profile.apps:
        preconditions = (
            f"saved {profile.apps[0]} credentials are available",
        )
    return replace(
        profile,
        entities=entities,
        required_inputs=normalized_parameters,
        preconditions=preconditions,
        positive_anchors=anchors,
    )


def render_when_to_use(profile: RetrievalProfile) -> str:
    if profile.intent.startswith("find the earliest released"):
        app_scope = f" within the user's {profile.apps[0].title()} library" if profile.apps else ""
        requested = profile.required_inputs[0] if profile.required_inputs else "attribute"
        return (
            f"Use when a task asks to find the earliest or oldest {profile.entities[0]} "
            f"by a specified {requested}{app_scope}, returning {profile.output} without modifying the collection."
        )
    if profile.side_effect == "sends one message":
        return (
            "Use when a task requires sending one message to a contact specified by name, "
            "including resolving that contact before performing the send action."
        )
    app_scope = f" in {', '.join(profile.apps)}" if profile.apps else ""
    effect = " without side effects" if profile.side_effect == "none" else f"; this {profile.side_effect}"
    inputs = (
        f" The task supplies {', '.join(_humanize(value) for value in profile.required_inputs)}."
        if profile.required_inputs else ""
    )
    exclusions = (
        f" It {'; '.join(profile.negative_constraints)}."
        if profile.negative_constraints else ""
    )
    return (
        f"Use when a task needs to {profile.intent}{app_scope}, "
        f"producing {profile.output}{effect}.{inputs}{exclusions}"
    )


def render_tool_name(
    profile: RetrievalProfile,
    api_names: Sequence[str],
    source_queries: Sequence[str] = (),
) -> str:
    """Create a deterministic, business-semantic name from API + Operation IR."""
    del source_queries  # Reserved for deterministic vocabulary enrichment.
    resource = _method_resource(api_names)
    if not resource:
        resource = profile.entities[0] if profile.entities else "result"
    app = profile.apps[0] if len(profile.apps) == 1 else ""
    scoped_resource = "_".join(part for part in (app, resource) if part)
    operations = {item.operation for item in profile.constraints}

    if profile.tool_type == "action":
        action = _slug(profile.intent) or "perform_action"
        return f"tool_{action}"[:100].rstrip("_")
    if "count" in operations:
        stem = f"count_{scoped_resource}"
    elif "argmin" in operations:
        stem = f"find_earliest_{scoped_resource}"
    elif "argmax" in operations:
        stem = f"find_maximum_{scoped_resource}"
    elif "paginate" in operations or "filter" in operations:
        stem = f"list_{scoped_resource}"
    else:
        stem = f"list_{scoped_resource}"

    semantic_inputs = [
        _slug(value)
        for value in profile.required_inputs
        if value not in {"access_token", "token", "username", "password"}
    ]
    if ("filter" in operations or "paginate" in operations) and semantic_inputs:
        stem += f"_by_{semantic_inputs[0]}"
    return f"tool_{_slug(stem)}"[:100].rstrip("_")


def render_retrieval_text(profile: RetrievalProfile) -> str:
    constraints = "; ".join(item.description for item in profile.constraints) or "none"
    return "\n".join((
        f"Task intent: {profile.intent}.",
        f"Tool type: {profile.tool_type}.",
        f"Applications: {', '.join(profile.apps) or 'not app-specific'}.",
        f"Entities: {', '.join(profile.entities)}.",
        f"Required inputs: {', '.join(profile.required_inputs) or 'none'}.",
        f"Selection constraints: {constraints}.",
        f"Returns: {profile.output}.",
        f"Side effects: {profile.side_effect}.",
        f"Semantic anchors: {', '.join(profile.positive_anchors)}.",
        f"Do not use when: {'; '.join(profile.negative_constraints) or 'not applicable'}.",
    ))


def normalize_source_query(query: str, profile: RetrievalProfile) -> str:
    value = re.sub(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", "<email>", str(query or ""))
    value = re.sub(r"\b\d+(?:\.\d+)?\b", "<number>", value)
    return " ".join(value.lower().split())


def _contains_any(text: str, values: Iterable[str]) -> bool:
    return any(value and value.lower().replace("_", " ") in text for value in values)


def validate_source_query_coverage(
    profile: RetrievalProfile,
    queries: Sequence[str],
    embedder: Any = None,
) -> CoverageResult:
    """Require every source query to express the profile's core task semantics."""
    if not queries:
        return CoverageResult(0, 0.0, None, None, False, ("no source queries",))
    row_scores: list[float] = []
    failures: list[str] = []
    semantic_vectors = None
    if embedder is not None:
        texts = [render_retrieval_text(profile), *queries]
        semantic_vectors = embedder.encode(texts, normalize_embeddings=True)

    for index, raw_query in enumerate(queries):
        query = normalize_source_query(raw_query, profile)
        if profile.tool_type == "auth":
            app_match = _contains_any(query, profile.apps)
            row_scores.append(1.0 if app_match else 0.0)
            if not app_match:
                failures.append(f"source query {index} misses authenticated app scope")
            continue
        entity_match = any(_contains_any(query, _ENTITY_ALIASES.get(entity, (entity,))) for entity in profile.entities)
        if profile.side_effect == "sends one message":
            operation_match = _contains_any(query, ("send", "text", "message"))
        elif any(item.operation == "argmin" and ("release" in item.field or "date" in item.field) for item in profile.constraints):
            operation_match = _contains_any(query, ("earliest", "oldest", "first released", "first-released"))
        else:
            operation_match = _contains_any(query, profile.positive_anchors)
        scope_values = (*profile.apps, "library", "saved") if profile.apps else profile.positive_anchors
        scope_match = _contains_any(query, scope_values)
        score = (float(entity_match) + float(operation_match) + float(scope_match)) / 3.0
        row_scores.append(score)
        if not entity_match or not operation_match:
            failures.append(f"source query {index} misses core entity or operation semantics")

    minimum_similarity = mean_similarity = None
    if semantic_vectors is not None:
        base = semantic_vectors[0]
        similarities = [float((base * item).sum()) for item in semantic_vectors[1:]]
        minimum_similarity = min(similarities)
        mean_similarity = sum(similarities) / len(similarities)
    field_coverage = sum(row_scores) / len(row_scores)
    covered_source_count = sum(score >= 2.0 / 3.0 for score in row_scores)
    minimum_covered_sources = min(2, len(queries))
    return CoverageResult(
        source_count=len(queries),
        field_coverage=field_coverage,
        minimum_similarity=minimum_similarity,
        mean_similarity=mean_similarity,
        validated=(
            field_coverage >= 2.0 / 3.0
            and covered_source_count >= minimum_covered_sources
        ),
        failure_reasons=tuple(failures),
        covered_source_count=covered_source_count,
        query_coverage=tuple(row_scores),
    )
