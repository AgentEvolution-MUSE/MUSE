"""Structured environment profile data and phase-specific guidance."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from loguru import logger


@dataclass
class EnvEntityOperation:
    name: str
    description: str


@dataclass
class EnvEntity:
    name: str
    description: str
    attrs: Dict[str, str] = field(default_factory=dict)
    operations: List[EnvEntityOperation] = field(default_factory=list)


@dataclass
class TaskPreference:
    num_entities: int = 2
    num_operations: int = 3
    difficulty: int = 2

    @property
    def difficulty_description(self) -> str:
        mapping = {
            1: (
                "Easy: Involves only one entity or one attribute. "
                "No cross-entity or cross-attribute dependencies."
            ),
            2: (
                "Medium: Involves multiple entities or attributes, "
                "but operations are independent of each other. "
                "No prerequisite conditions or sequential dependencies."
            ),
            3: (
                "Hard: Involves multiple entities or attributes, "
                "and operations require prior condition checks or "
                "depend on the results of previous steps. "
                "Requires reasoning and decision-making."
            ),
        }
        return mapping.get(self.difficulty, mapping[2])


def _read_preferred(mapping: Dict, primary: str, alias: str, default):
    if primary in mapping:
        return mapping[primary]
    if alias in mapping:
        return mapping[alias]
    return default


def _as_int(value, field_name: str, source: str) -> int:
    if isinstance(value, bool):
        raise ValueError(
            f"{source}: {field_name} must be an integer; got {value!r}"
        )
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        normalized = value.strip()
        digits = normalized[1:] if normalized[:1] in {"+", "-"} else normalized
        if digits and digits.isdecimal():
            return int(normalized)
    raise ValueError(
        f"{source}: {field_name} must be an integer; got {value!r}"
    )


def _validate_non_empty_name(value, field_name: str, source: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"{source}: {field_name} must be a non-empty string; "
            f"got {value!r}"
        )


def apply_task_preference_config(
    profile: "EnvProfile",
    task_preference_config: Optional[Dict[str, int]],
    source: str = "supervision_generator.task_preference",
) -> "EnvProfile":
    """Apply YAML task_preference overrides to an EnvProfile in place."""
    if not task_preference_config:
        profile.validate(source=source)
        return profile

    current = profile.task_preference
    profile.task_preference = TaskPreference(
        num_entities=_as_int(
            task_preference_config.get("num_entities", current.num_entities),
            "task_preference.num_entities",
            source,
        ),
        num_operations=_as_int(
            task_preference_config.get(
                "num_operations", current.num_operations
            ),
            "task_preference.num_operations",
            source,
        ),
        difficulty=_as_int(
            task_preference_config.get("difficulty", current.difficulty),
            "task_preference.difficulty",
            source,
        ),
    )
    profile.validate(source=source)
    return profile


class EnvProfile:
    def __init__(
        self,
        name: str = "Default User",
        background: str = "A general user interacting with the environment.",
        task_preference: Optional[TaskPreference] = None,
    ):
        self.name = name
        self.background = background
        self.task_preference = task_preference or TaskPreference()
        self._entities: List[EnvEntity] = []
        self._rubrics: List[str] = []

    def add_entity(self, entity: EnvEntity) -> None:
        self._entities.append(entity)

    def add_entities(self, entities: List[EnvEntity]) -> None:
        self._entities.extend(entities)

    def add_rubric(self, rubric: str) -> None:
        self._rubrics.append(rubric)

    @property
    def entities(self) -> List[EnvEntity]:
        return self._entities

    def validate(self, source: str = "EnvProfile") -> None:
        preference = self.task_preference
        num_entities = _as_int(
            preference.num_entities,
            "task_preference.num_entities",
            source,
        )
        num_operations = _as_int(
            preference.num_operations,
            "task_preference.num_operations",
            source,
        )
        difficulty = _as_int(
            preference.difficulty,
            "task_preference.difficulty",
            source,
        )
        preference.num_entities = num_entities
        preference.num_operations = num_operations
        preference.difficulty = difficulty

        if num_entities < 1:
            raise ValueError(
                f"{source}: task_preference.num_entities must be >= 1; "
                f"got {num_entities!r}"
            )
        if num_operations < 1:
            raise ValueError(
                f"{source}: task_preference.num_operations must be >= 1; "
                f"got {num_operations!r}"
            )
        if difficulty not in {1, 2, 3}:
            raise ValueError(
                f"{source}: task_preference.difficulty must be one of "
                f"{{1, 2, 3}}; got {difficulty!r}"
            )

        for entity_index, entity in enumerate(self._entities):
            _validate_non_empty_name(
                entity.name,
                f"entities[{entity_index}].name",
                source,
            )
            for operation_index, operation in enumerate(entity.operations):
                _validate_non_empty_name(
                    operation.name,
                    f"entities[{entity_index}].operations[{operation_index}].name",
                    source,
                )

    def get_environment_instruction(self) -> str:
        parts = [
            "### Environment Overview",
            (
                f"- **User Name**: {self.name}\n"
                f"- **User Background**: {self.background}"
            ),
        ]
        if self._entities:
            parts.append("\n### Entities in the Environment")
            for entity in self._entities:
                parts.append(f"#### Entity: {entity.name}")
                parts.append(f"- Description: {entity.description}")
                if entity.attrs:
                    parts.append("- Attributes:")
                    for attr_name, attr_desc in entity.attrs.items():
                        parts.append(f"  - **{attr_name}**: {attr_desc}")
                if entity.operations:
                    parts.append("- Available Operations:")
                    for operation in entity.operations:
                        parts.append(
                            f"  - **{operation.name}**: "
                            f"{operation.description}"
                        )
                parts.append("")
        return "\n".join(parts)

    def get_exploration_preference_instruction(self) -> str:
        preference = self.task_preference
        parts = [
            "### Exploration Coverage Targets",
            (
                "Treat these preferences as exploration targets rather "
                "than mandatory quotas."
            ),
            (
                f"- Seek coherent workflows involving around "
                f"{preference.num_entities} related entities or "
                "applications when supported by the environment."
            ),
            (
                f"- Seek around {preference.num_operations} meaningful "
                "operations that contribute to the workflow."
            ),
            (
                "- Prefer workflows matching this relation difficulty: "
                f"{preference.difficulty_description}"
            ),
            (
                "- Prioritize data dependencies where the output of one "
                "operation becomes a later input or condition."
            ),
            (
                "- Prefer coherent workflows where a value or condition "
                "produced in one business domain is consumed by an "
                "operation in another domain."
            ),
            (
                "- A multi-domain workflow must contain an actual data or "
                "control dependency."
            ),
            (
                "- Do not combine unrelated entities or operations merely "
                "to satisfy counts."
            ),
            (
                "- Do not combine independent workflows merely to mention "
                "more domains."
            ),
            (
                "- Documentation lookup, authentication, retries, and "
                "failed calls do not by themselves satisfy the "
                "meaningful-operation target."
            ),
            (
                "- If current evidence cannot support a coherent complex "
                "workflow, continue exploring related capabilities or "
                "retain a simpler coherent workflow."
            ),
            (
                "- If current evidence cannot support a grounded "
                "dependency, retain a simpler single-domain workflow."
            ),
        ]
        if self._rubrics:
            parts.append("\n**Exploration Rubrics**:")
            parts.extend(f"- {rubric}" for rubric in self._rubrics)
        return "\n".join(parts)

    def get_exploration_instruction(
        self,
        include_task_preference: bool = True,
    ) -> str:
        parts = [self.get_environment_instruction()]
        if include_task_preference:
            parts.append(self.get_exploration_preference_instruction())
        return "\n\n".join(part for part in parts if part.strip())

    def get_instruction(self) -> str:
        """Compatibility alias for the exploration instruction."""
        return self.get_exploration_instruction()

    def get_task_preference_instruction(self) -> str:
        preference = self.task_preference
        parts = [
            "### Target Task Characteristics",
            "Use the following values as preferred complexity targets:",
            (
                f"- approximately {preference.num_entities} related "
                "entities or applications"
            ),
            (
                f"- approximately {preference.num_operations} meaningful "
                "operations"
            ),
            f"- relation difficulty: {preference.difficulty_description}",
            "",
            "These targets never override trajectory evidence.",
            (
                "Generate a task only when the trajectory demonstrates "
                "the required entities, operations, ordering constraints, "
                "conditions, and data dependencies."
            ),
            "Do not combine unrelated exploration branches.",
            (
                "Do not invent an operation, dependency, entity state, "
                "credential, identifier, or result that is not supported "
                "by the trajectory."
            ),
            "A simpler grounded task is preferable to a complex unsupported task.",
            "If no coherent task is supported, return no task.",
        ]
        if self._rubrics:
            parts.append("\n**Rubrics**:")
            parts.extend(f"- {rubric}" for rubric in self._rubrics)
        return "\n".join(parts)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "background": self.background,
            "entities": [
                {
                    "name": entity.name,
                    "description": entity.description,
                    "attrs": entity.attrs,
                    "operations": [
                        {"name": op.name, "description": op.description}
                        for op in entity.operations
                    ],
                }
                for entity in self._entities
            ],
            "task_preference": {
                "num_entities": self.task_preference.num_entities,
                "num_operations": self.task_preference.num_operations,
                "difficulty": self.task_preference.difficulty,
            },
            "rubrics": self._rubrics,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False)

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as file:
            file.write(self.to_json())
        logger.info(f"EnvProfile saved to {path}")

    @classmethod
    def from_dict(cls, data: dict, source: str = "EnvProfile") -> "EnvProfile":
        if not isinstance(data, dict):
            raise ValueError(
                f"{source}: profile root must be a JSON object; "
                f"got {type(data).__name__}"
            )
        tp = data.get("task_preference", {})
        if not isinstance(tp, dict):
            raise ValueError(
                f"{source}: task_preference must be an object; "
                f"got {type(tp).__name__}"
            )

        task_pref = TaskPreference(
            num_entities=_as_int(
                tp.get("num_entities", 2),
                "task_preference.num_entities",
                source,
            ),
            num_operations=_as_int(
                _read_preferred(tp, "num_operations", "num_opts", 3),
                "task_preference.num_operations",
                source,
            ),
            difficulty=_as_int(
                _read_preferred(tp, "difficulty", "relation_difficulty", 2),
                "task_preference.difficulty",
                source,
            ),
        )
        profile = cls(
            name=data.get("name", "Default User"),
            background=data.get("background", ""),
            task_preference=task_pref,
        )

        entities = data.get("entities", [])
        if not isinstance(entities, list):
            raise ValueError(
                f"{source}: entities must be a list; "
                f"got {type(entities).__name__}"
            )
        for entity_index, entity_data in enumerate(entities):
            if not isinstance(entity_data, dict):
                raise ValueError(
                    f"{source}: entities[{entity_index}] must be an object"
                )
            raw_operations = _read_preferred(
                entity_data, "operations", "opts", []
            )
            if not isinstance(raw_operations, list):
                raise ValueError(
                    f"{source}: entities[{entity_index}].operations must be a list"
                )
            operations = []
            for operation_index, operation in enumerate(raw_operations):
                if not isinstance(operation, dict):
                    raise ValueError(
                        f"{source}: entities[{entity_index}]."
                        f"operations[{operation_index}] must be an object"
                    )
                operations.append(
                    EnvEntityOperation(
                        name=operation.get("name", ""),
                        description=operation.get("description", ""),
                    )
                )
            profile.add_entity(
                EnvEntity(
                    name=entity_data.get("name", ""),
                    description=entity_data.get("description", ""),
                    attrs=entity_data.get("attrs", {}),
                    operations=operations,
                )
            )

        for rubric in data.get("rubrics", []):
            profile.add_rubric(str(rubric))

        profile.validate(source=source)
        return profile

    @classmethod
    def load(cls, path: str) -> "EnvProfile":
        resolved = Path(path).expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(
                f"EnvProfile file does not exist: {resolved}"
            )
        try:
            with resolved.open("r", encoding="utf-8") as file:
                data = json.load(file)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid EnvProfile JSON at {resolved}: {exc.msg}"
            ) from exc

        profile = cls.from_dict(data, source=str(resolved))
        logger.info(f"EnvProfile loaded from {resolved}")
        return profile
