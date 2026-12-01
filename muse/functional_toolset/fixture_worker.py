"""Isolated execution worker for generated Functional Tool fixtures."""

from __future__ import annotations

import inspect
import pickle
import sys
from typing import Any, Sequence


class _FixtureAny:
    def get(self, _key: Any, _default: Any = None) -> "_FixtureAny":
        return self

    def __getitem__(self, _key: Any) -> "_FixtureAny":
        return self

    def __getattr__(self, _name: str) -> "_FixtureAny":
        return self

    def __iter__(self):
        yield self

    def __len__(self) -> int:
        return 1

    def __bool__(self) -> bool:
        return True

    def __eq__(self, _other: Any) -> bool:
        return True

    def __str__(self) -> str:
        return "fixture"


def _fixture(schema: Any) -> Any:
    if isinstance(schema, dict):
        return {key: _fixture(value) for key, value in schema.items()}
    if isinstance(schema, list):
        if not schema:
            return []
        item_schema = schema[0]
        if item_schema in ("str", "int", "float", "bool", "null", None):
            return [_FixtureAny()]
        return [_fixture(item_schema)]
    if schema is None:
        return _FixtureAny()
    return {
        "str": "fixture",
        "int": 1,
        "float": 1.0,
        "bool": True,
        "null": None,
    }.get(schema, {})


class _ApiProxy:
    def __init__(self, recorder: list[str], schemas: Sequence[Any], path: str = "apis"):
        self._recorder = recorder
        self._schemas = schemas
        self._path = path

    def __getattr__(self, name: str) -> "_ApiProxy":
        return _ApiProxy(self._recorder, self._schemas, f"{self._path}.{name}")

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        index = len(self._recorder)
        self._recorder.append(self._path)
        schema = self._schemas[index] if index < len(self._schemas) else None
        return _fixture(schema)


def _neutral_argument(parameter: inspect.Parameter) -> Any:
    if parameter.default is not inspect.Parameter.empty:
        return parameter.default
    annotation = parameter.annotation
    if annotation in (int, float):
        return annotation(1)
    if annotation is bool:
        return True
    if any(marker in parameter.name.lower() for marker in (
        "count", "index", "limit", "offset", "page", "size", "year"
    )):
        return 1
    if any(marker in parameter.name.lower() for marker in (
        "_ids", "items", "messages", "records", "songs", "transactions"
    )):
        return [_FixtureAny(), _FixtureAny()]
    return "fixture"


def _execute(payload: dict[str, Any]) -> dict[str, Any]:
    observed: list[str] = []
    safe_builtins = {
        "ValueError": ValueError,
        "RuntimeError": RuntimeError,
        "len": len,
        "next": next,
        "range": range,
        "enumerate": enumerate,
        "min": min,
        "max": max,
        "sum": sum,
        "sorted": sorted,
        "list": list,
        "dict": dict,
        "set": set,
        "tuple": tuple,
        "str": str,
        "int": int,
        "float": float,
        "bool": bool,
    }
    namespace = {
        "__builtins__": safe_builtins,
        "apis": _ApiProxy(observed, payload["response_schemas"]),
    }
    try:
        compiled = compile(payload["code"], "<generated-tool>", "exec")
        exec(compiled, namespace, namespace)
        function = namespace[payload["function_name"]]
        positional = []
        keywords = {}
        for parameter in inspect.signature(function).parameters.values():
            value = _neutral_argument(parameter)
            if parameter.kind in (
                parameter.POSITIONAL_ONLY,
                parameter.POSITIONAL_OR_KEYWORD,
            ):
                positional.append(value)
            elif parameter.kind is parameter.KEYWORD_ONLY:
                keywords[parameter.name] = value
        function(*positional, **keywords)
    except Exception as exc:
        return {
            "ok": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "observed": tuple(observed),
        }
    return {"ok": True, "observed": tuple(observed)}


def main() -> None:
    payload = pickle.load(sys.stdin.buffer)
    pickle.dump(_execute(payload), sys.stdout.buffer)
    sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
