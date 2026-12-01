"""Environment boundary for trajectory-to-Operation-IR extraction.

The release supplies the AppWorld adapter. Other environments require their
own adapter to avoid misinterpreting structured traces as Python.
"""

from __future__ import annotations

from typing import Any, Protocol

from .operation_ir import OperationGraph, extract_operation_graph


class ToolIRAdapter(Protocol):
    env_type: str

    def extract_graph(self, result: dict[str, Any]) -> OperationGraph:
        """Convert one environment trajectory into a shared OperationGraph."""


class AppWorldToolIRAdapter:
    env_type = "appworld"

    def extract_graph(self, result: dict[str, Any]) -> OperationGraph:
        return extract_operation_graph(result)


def get_tool_ir_adapter(env_type: str) -> ToolIRAdapter:
    normalized = str(env_type or "").strip().lower()
    if normalized in {"appworld", "test"}:
        return AppWorldToolIRAdapter()
    raise NotImplementedError(f"Tool IR adapter is not implemented for environment {normalized!r}.")
