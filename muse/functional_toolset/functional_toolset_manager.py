"""
Toolset Manager - Extract and manage reusable code tools from trajectories.

This module provides modular toolset management, following the service-oriented AgentEvolver architecture,
and extracts common code patterns from agent trajectories into reusable tool functions.

Tool candidates are generated only from dependency-preserving API subsequences that
repeat across distinct tasks.  Same-task repetition is deliberately insufficient.
"""

import re
import ast
import json
import logging
import os
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence, Set, Tuple, TypeAlias, Union
from collections import Counter, defaultdict
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
import torch
from sentence_transformers import SentenceTransformer
from .execution_validation import ValidationResult, validate_operation_pattern_tool, validate_pattern_tool
from .operation_ir import OperationGraph
from .ir_adapter import get_tool_ir_adapter
from .operation_mining import OperationPattern, mine_repeated_operation_subgraphs
from .operation_synthesis import OperationToolSynthesizer
from .retrieval_profile import (
    build_retrieval_profile,
    finalize_retrieval_profile,
    render_tool_name,
    render_retrieval_text,
    render_when_to_use,
    validate_source_query_coverage,
)
from .runtime_observation import observation_has_execution_error
from .api_roles import canonical_operation_families, classify_api, pattern_is_tool_worthy
from .trajectory_analysis import TrajectoryAnalysis, TrajectoryAnalysisCache
from muse.type_contracts import JsonValue


OperationValue: TypeAlias = Union[
    Any,
    JsonValue,
    tuple["OperationValue", ...],
]
ToolPayload: TypeAlias = Union[
    Any,
    JsonValue,
    "ToolFunction",
    OperationPattern,
    OperationGraph,
    TrajectoryAnalysis,
    ValidationResult,
    SentenceTransformer,
    torch.Tensor,
]
ToolRecord: TypeAlias = Dict[str, ToolPayload]
ToolInferenceCallable: TypeAlias = Callable[[List[Dict[str, str]]], Awaitable[str]]
EmbedModelProvider: TypeAlias = Callable[[], SentenceTransformer]
try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover - production environments include tqdm
    def tqdm(iterable=None, **kwargs):
        return _NullProgress(iterable)

    class _NullProgress:
        def __init__(self, iterable=None):
            self._iterable = iterable if iterable is not None else ()

        def __iter__(self):
            return iter(self._iterable)

        def update(self, _count=1):
            return None

        def set_postfix(self, **_kwargs):
            return None

        def close(self):
            return None
_HAS_EMBED = True


def _utc_timestamp() -> str:
    """Return a stable, sortable timestamp for persisted Tool metadata."""
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")



@dataclass
class CodeSnippet:
    """[Toolset] A code snippet extracted from trajectories."""
    code: str                 # Extracted code snippet.
    frequency: int = 1        # Occurrence frequency.
    success_count: int = 0    # Number of successes.
    task_ids: Set[str] = field(default_factory=set)   # Source task IDs.
    context: str = ""         # Context information.

    def __hash__(self):
        return hash(self.code)

    def __eq__(self, other):
        return isinstance(other, CodeSnippet) and self.code == other.code


@dataclass
class ToolFunction:
    """[Toolset] A consolidated tool function with a utility score, following ExperienceManager."""
    name: str                  # Tool function name.
    code: str                  # Function code.
    description: str           # Tool description, focusing on its operation and relevant APIs.
    parameters: List[str] = field(default_factory=list)  # Parameter list.
    usage_count: int = 0       # Snippet occurrence count at generation time.
    success_rate: float = 0.0  # Success rate.
    score: float = 0.0         # Incremental utility score for updates/pruning.
    task_use_count: int = 0    # Number of tasks that employed the tool, for pruning without prematurely removing new tools.
    # Aligned with experience.when_to_use: a retrieval key that helps the model decide when to invoke the injected tool.
    runtime_use_count: int = 0
    runtime_success_count: int = 0
    runtime_success_rate: float = 0.0
    runtime_execution_count: int = 0
    runtime_execution_success_count: int = 0
    runtime_execution_failure_count: int = 0
    when_to_use: str = ""
    # Matches the top-level toolset.json env: {"type": "appworld"|..., "workspace_id": "..."?}. Retrieve/inject only tools matching the current runtime.
    env: ToolRecord = field(default_factory=dict)
    source_task_ids: List[str] = field(default_factory=list)
    mined_api_sequence: List[str] = field(default_factory=list)
    lifecycle: str = "candidate"
    lifecycle_reason: str = "newly_generated"
    tool_type: str = "analytical"
    apps: List[str] = field(default_factory=list)
    reference_apis: List[str] = field(default_factory=list)
    auth_apis: List[str] = field(default_factory=list)
    read_apis: List[str] = field(default_factory=list)
    action_apis: List[str] = field(default_factory=list)
    validation_level: str = "unvalidated"
    shadow_exposure_count: int = 0
    definition_count: int = 0
    call_count: int = 0
    execution_success_count: int = 0
    execution_failure_count: int = 0
    validation_task_ids: List[str] = field(default_factory=list)
    static_ab_count: int = 0
    static_ab_gain_sum: float = 0.0
    mined_operation_signature: List[OperationValue] = field(default_factory=list)
    retrieval_profile: ToolRecord = field(default_factory=dict)
    retrieval_text: str = ""
    source_query_coverage: ToolRecord = field(default_factory=dict)
    created_at_evolve_iteration: Optional[int] = None
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self):
        timestamp = _utc_timestamp()
        if not self.created_at:
            self.created_at = timestamp
        if not self.updated_at:
            self.updated_at = self.created_at

# Code extractor.
class CodeExtractor:
    """Extract Python code blocks from agent responses."""

    # Regular expressions for code extraction (see appworld_env.py).
    FULL_CODE_REGEX = r"```python\n(.*?)```"
    PARTIAL_CODE_REGEX = r".*```python\n(.*)"

    def __init__(self):
        self.logger = logging.getLogger("CodeExtractor")

    def extract_code_from_text(self, text: str) -> List[str]:
        """
        [CodeExtractor] Extract all Python code blocks from text.

        Args:
            text: Text that may contain code blocks.

        Returns:
            List[str]: Extracted code strings.
        """
        if not isinstance(text, str):
            return []

        code_blocks = []

        # Extract complete code blocks.
        for match in re.finditer(self.FULL_CODE_REGEX, text, flags=re.DOTALL):
            code = match.group(1).strip()
            if code:
                code_blocks.append(code)

        # Extract partial code blocks if no complete blocks were found.
        if not code_blocks:
            partial_match = re.match(self.PARTIAL_CODE_REGEX, text, flags=re.DOTALL)
            if partial_match:
                code = partial_match.group(1).strip()
                if code:
                    code_blocks.append(code)

        return code_blocks

    def extract_code_from_trajectory(self, trajectory: List[Dict]) -> List[Tuple[str, str]]:
        """
        [CodeExtractor] Extract code from a trajectory (message list).

        Args:
            trajectory: Message dictionaries with 'role' and 'content' fields.

        Returns:
            List[Tuple[str, str]]: List of (code, task_id) tuples.
        """
        code_snippets = []

        for step in trajectory:
            if isinstance(step, dict):
                role = step.get('role', '')
                content = step.get('content', '')

                if role == 'assistant' and content:
                    codes = self.extract_code_from_text(content)
                    task_id = step.get('task_id', '')
                    for code in codes:
                        code_snippets.append((code, task_id))

        return code_snippets


class CodeAnalyzer:
    """[Toolset] Analyze code snippets to identify patterns and common operations."""

    def __init__(self):
        self.logger = logging.getLogger("CodeAnalyzer")

    def extract_api_calls(self, code: str) -> List[str]:
        """
        [CodeAnalyzer] Extract API call patterns from code.

        Args:
            code: Python code string.

        Returns:
            List[str]: API call patterns, such as "apis.phone.get_friends".
        """
        api_patterns = []

        # Pattern: apis.*.method_name
        pattern = r'apis\.(\w+)\.(\w+)\s*\('
        matches = re.findall(pattern, code)

        for app_name, method_name in matches:
            api_patterns.append(f"apis.{app_name}.{method_name}")

        return api_patterns



class ToolGenerator:
    """[Toolset] Generate reusable tool code from task trajectories."""


    _OPERATION_TOOL_SYSTEM = """
You render one already-mined reusable operation graph as a Python function.
The graph, its data dependencies, and its API set are fixed by the caller.

Rules:
- Implement exactly the supplied operation nodes and no others.
- Do not add any API or operation outside the supplied graph.
- Every supplied node is required, including read, authentication, and action calls.
- Preserve filter, selection, aggregation, field, and side-effect semantics.
- A final return that exposes the graph's useful output is function packaging,
  not an extra operation; include it when the graph produces a value.
- Expose only values marked as task inputs as parameters.
- Never embed task-specific names, IDs, dates, credentials, or answers.
- Keep the function short: at most 12 meaningful statements.
- Return exactly one Python function in one ```python``` block.
""".strip()




    def __init__(
        self,
        agent_async_inference_fn: Optional[ToolInferenceCallable] = None,
    ):
        self.logger = logging.getLogger("ToolGenerator")
        self.agent_async_inference_fn = agent_async_inference_fn


    @staticmethod
    def _sanitize_scenario(text: str) -> str:
        """Keep task topology for prompting without copying task-specific values."""
        value = str(text or "")
        value = re.sub(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", "<email>", value)
        value = re.sub(r"(['\"])(?:(?!\1).){3,}\1", r"\1<value>\1", value)
        value = re.sub(r"\b\d+(?:\.\d+)?\b", "<number>", value)
        return " ".join(value.split())[:400]

    @staticmethod
    def _sanitize_code_example(code: str) -> str:
        """Preserve operation structure while replacing task-specific literals."""
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return ToolGenerator._sanitize_scenario(code)

        class LiteralSanitizer(ast.NodeTransformer):
            def visit_JoinedStr(self, node: ast.JoinedStr):
                sanitized_values: list[ast.AST] = []
                for value in node.values:
                    if isinstance(value, ast.Constant):
                        sanitized_values.append(
                            ast.copy_location(ast.Constant(value="<text>"), value)
                        )
                    elif isinstance(value, ast.FormattedValue):
                        value.value = self.visit(value.value)
                        if value.format_spec is not None:
                            value.format_spec = self.visit(value.format_spec)
                        sanitized_values.append(value)
                node.values = sanitized_values
                return node

            def visit_Constant(self, node: ast.Constant):
                if node.value is None or isinstance(node.value, bool):
                    return node
                replacement = (
                    "task_input_number"
                    if isinstance(node.value, (int, float))
                    else "task_input_value"
                )
                return ast.copy_location(ast.Name(id=replacement, ctx=ast.Load()), node)

        sanitized = LiteralSanitizer().visit(tree)
        ast.fix_missing_locations(sanitized)
        return ast.unparse(sanitized)[:1000]


    async def generate_tool_for_operation_pattern(
        self,
        pattern: OperationPattern,
        graphs: List[OperationGraph],
        env_payload: Optional[ToolRecord] = None,
    ) -> Optional[ToolFunction]:
        """Render a fixed OperationPattern; the LLM may not choose its scope."""
        if not pattern.occurrences or not self.agent_async_inference_fn:
            return None
        profile = build_retrieval_profile(pattern)
        coverage = validate_source_query_coverage(profile, pattern.source_queries)
        intent_slug = re.sub(r"[^a-z0-9]+", "_", profile.intent.lower()).strip("_")
        fallback_name = f"tool_{intent_slug}"[:100].rstrip("_")
        source_examples: list[str] = []
        seen_examples: set[str] = set()
        for occurrence in pattern.occurrences:
            graph = graphs[occurrence.graph_index]
            for block in getattr(graph, "source_code_blocks", []) or []:
                block_code = getattr(block, "code", block)
                if not isinstance(block_code, str):
                    continue
                if not any(api_name in block_code for api_name in pattern.api_names):
                    continue
                try:
                    example = self._sanitize_code_example(block_code)
                except Exception as exc:
                    self.logger.warning(
                        f'[Toolset] Failed to structurally sanitize one source example for {pattern.operation_kinds}; using text fallback: {exc}',
                    )
                    example = self._sanitize_scenario(block_code)
                if example and example not in seen_examples:
                    source_examples.append(example)
                    seen_examples.add(example)
                if len(source_examples) >= 3:
                    break
            if len(source_examples) >= 3:
                break
        prompt = "\n".join((
            f"Function name: {fallback_name}",
            f"Tool type: {pattern.tool_type}",
            f"Canonical operation graph: {json.dumps(pattern.canonical_signature, ensure_ascii=False)}",
            f"Allowed APIs: {json.dumps(pattern.api_names)}",
            f"Retrieval profile: {json.dumps(profile.to_dict(), ensure_ascii=False)}",
            "Sanitized source scenarios:",
            *(f"- {self._sanitize_scenario(query)}" for query in pattern.source_queries[:8]),
            "Sanitized source operation examples:",
            *(f"```python\n{example}\n```" for example in source_examples),
            "Output only the function code block.",
        ))
        try:
            response_text = await self.agent_async_inference_fn([
                {"role": "system", "content": self._OPERATION_TOOL_SYSTEM},
                {"role": "user", "content": prompt},
            ])
            tool_code = self._parse_python_block(response_text)
            if not tool_code:
                return None
            current_name = self._first_function_name_from_code(tool_code)
            if not current_name:
                return None
            if current_name != fallback_name:
                tool_code = self._rename_first_function(tool_code, current_name, fallback_name)
            successes = sum(1 for item in pattern.occurrences if graphs[item.graph_index].success)
            return ToolFunction(
                name=fallback_name,
                code=tool_code.strip(),
                description=profile.intent,
                parameters=self._extract_parameters_from_ast(tool_code),
                usage_count=len(pattern.occurrences),
                success_rate=successes / len(pattern.occurrences),
                score=pattern.mean_score,
                when_to_use=render_when_to_use(profile),
                env=dict(env_payload or {}),
                source_task_ids=list(pattern.task_ids),
                mined_api_sequence=list(pattern.api_names),
                tool_type=pattern.tool_type,
                mined_operation_signature=list(pattern.canonical_signature),
                retrieval_profile=profile.to_dict(),
                retrieval_text=render_retrieval_text(profile),
                source_query_coverage=coverage.to_dict(),
            )
        except Exception as exc:
            self.logger.warning(f'Operation Tool generation failed for {pattern.operation_kinds}: {exc}')
            return None

    async def repair_tool_for_operation_pattern(
        self,
        tool: ToolFunction,
        pattern: OperationPattern,
        validation: ValidationResult,
    ) -> Optional[ToolFunction]:
        """Perform one constrained repair using the validator's structural diff."""
        if not self.agent_async_inference_fn:
            return None
        prompt = "\n".join((
            f"Function name: {tool.name}",
            f"Canonical operation graph: {json.dumps(pattern.canonical_signature, ensure_ascii=False)}",
            f"Allowed APIs: {json.dumps(pattern.api_names)}",
            f"Validation diff: {json.dumps(validation.details or {}, ensure_ascii=False, default=str)}",
            "Current invalid implementation:",
            "```python",
            tool.code,
            "```",
            "Repair only the reported mismatch. Output only the corrected function code block.",
        ))
        try:
            response_text = await self.agent_async_inference_fn([
                {"role": "system", "content": self._OPERATION_TOOL_SYSTEM},
                {"role": "user", "content": prompt},
            ])
            repaired_code = self._parse_python_block(response_text)
            if not repaired_code:
                return None
            current_name = self._first_function_name_from_code(repaired_code)
            if not current_name:
                return None
            if current_name != tool.name:
                repaired_code = self._rename_first_function(
                    repaired_code, current_name, tool.name
                )
            return dataclasses.replace(
                tool,
                code=repaired_code.strip(),
                parameters=self._extract_parameters_from_ast(repaired_code),
            )
        except Exception as exc:
            self.logger.warning(
                f'Operation Tool targeted repair failed for {pattern.operation_kinds}: {exc}',
            )
            return None


    @staticmethod
    def _first_function_name_from_code(code: str) -> Optional[str]:
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return None
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                return node.name
        return None





    @staticmethod
    def _rename_first_function(tool_code: str, old_name: str, new_name: str) -> str:
        if not old_name or old_name == new_name:
            return tool_code
        return re.sub(
            rf"(^\s*def\s+){re.escape(old_name)}(\s*\()",
            rf"\1{new_name}\2",
            tool_code,
            count=1,
            flags=re.MULTILINE,
        )






    @staticmethod
    def _parse_python_block(text: str) -> Optional[str]:
        if "```python" in text:
            parts = text.split("```python", 1)[1].split("```", 1)
            return parts[0].strip() if parts else None
        if "```" in text:
            parts = text.split("```", 1)[1].split("```", 1)
            return parts[0].strip() if parts else None
        return None

    @staticmethod
    def _extract_parameters_from_ast(code: str) -> List[str]:
        try:
            tree = ast.parse(code)
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef):
                    return [a.arg for a in node.args.args]
            return []
        except SyntaxError:
            return []



class FunctionalToolsetManager:
    """
    [Toolset] Main manager coordinating code extraction, analysis, and tool generation,
    with a unified interface for agent toolset management.
    """

    def __init__(
        self,
        config: Optional[Dict] = None,
        embed_model: Optional[SentenceTransformer] = None,
        embed_model_provider: Optional[EmbedModelProvider] = None,
        agent_async_inference_fn: Optional[ToolInferenceCallable] = None,
    ):
        """
        Initialize the main toolset manager.

        Args:
            config: Configuration dictionary with optional settings:
                - min_success_rate: Minimum success rate for tool inclusion (default: 0.5).
                - max_tools: Maximum number of tools to maintain (default: 50).
                - toolset_dir: Directory for saving/loading toolsets (default: ./toolsets).
            embed_model: Optional SentenceTransformer instance shared with MUSE experience.
                Providing it avoids reloading and duplicate GPU memory consumption.
            agent_async_inference_fn: Optional asynchronous Agent inference interface. If provided,
                generate or repair tool function code through the shared Broker/AsyncLLMEngine.
        """
        # config is the full YAML dictionary, with toolset parameters nested under config['toolset'].
        full_config = config or {}
        self.config = full_config.get('functional_toolset', full_config)  # Prefer the toolset subconfiguration.
        self._full_config = full_config  # Retain the full configuration for cross-module references such as experience.embedding_model.
        self.logger = logging.getLogger("FunctionalToolsetManager")

        self.min_success_rate = self.config.get('min_success_rate', 0.0)
        self.min_local_execution_success_rate = float(
            self.config.get(
                "min_local_execution_success_rate",
                self.min_success_rate,
            )
        )
        self.source_synthesis_mode = str(
            self.config.get("source_synthesis_mode", "deterministic_ast")
        )
        self.max_tools = self.config.get('max_tools', 50)
        self.toolset_dir = Path(self.config.get('toolset_dir', './toolsets'))
        self.toolset_dir.mkdir(parents=True, exist_ok=True)

        # Utility and pruning, aligned with experience_manager.
        self.utility_momentum = self.config.get('utility_momentum', 0.6)
        self.utility_update_mode = str(
            self.config.get(
                "utility_update_mode",
                "task_delta_vs_global_delta",
            )
        )
        if self.utility_update_mode != "task_delta_vs_global_delta":
            raise ValueError(
                "Unsupported Tool utility_update_mode: "
                f"{self.utility_update_mode!r}"
            )
        self.prune_threshold = self.config.get('prune_threshold', -2.0)
        self.min_usage_for_prune = self.config.get('min_usage_for_prune', 5)
        self.min_runtime_success_rate = self.config.get('min_runtime_success_rate', 0.25)
        self.min_runtime_uses_for_gate = self.config.get('min_runtime_uses_for_gate', 5)

        # Score-gated injection: inject only verified tools with score >= min_inject_score into the prompt.
        self.min_inject_score = self.config.get('min_inject_score', 0.0)
        # Thin api_docs / supervisor-password wrappers may enter the store but require higher injection scores to avoid context pollution.
        self.low_value_wrapper_min_inject_score = self.config.get(
            'low_value_wrapper_min_inject_score',
            max(self.min_inject_score, 0.6),
        )
        # If True, also extract code from score==0 trajectories during proposal (debug only, to test the tool pipeline when all rollouts fail).
        self.include_zero_score_snippets: bool = self.config.get("include_zero_score_snippets", False)
        self.min_cross_task_support = int(self.config.get("min_cross_task_support", 2))
        self.min_sequence_length = int(self.config.get("min_sequence_length", 2))
        self.max_sequence_length = int(self.config.get("max_sequence_length", 5))
        self.mining_mode = str(self.config.get("mining_mode", "operation_ir"))
        self.min_ir_nodes = int(self.config.get("min_ir_nodes", self.min_sequence_length))
        self.max_ir_nodes = int(self.config.get("max_ir_nodes", self.max_sequence_length))
        self.max_tool_code_chars = int(self.config.get("max_tool_code_chars", 1200))
        self.max_tool_statements = int(self.config.get("max_tool_statements", 12))
        self.generation_repair_attempts = int(
            self.config.get("generation_repair_attempts", 1)
        )
        self.expand_on_call = bool(self.config.get("expand_on_call", True))
        profile_cfg = self.config.get("retrieval_profile", {}) or {}
        self.require_source_query_coverage = bool(profile_cfg.get("require_source_query_coverage", False))
        self.profile_semantic_weight = float(profile_cfg.get("semantic_weight", 0.65))
        self.profile_app_entity_weight = float(profile_cfg.get("app_entity_weight", 0.15))
        self.profile_input_output_weight = float(profile_cfg.get("input_output_weight", 0.10))
        self.profile_effect_weight = float(profile_cfg.get("effect_weight", 0.10))
        self.require_fixture_validation = bool(self.config.get("require_fixture_validation", True))
        self.fixture_validation_timeout_seconds = float(
            self.config.get("fixture_validation_timeout_seconds", 5.0)
        )
        if self.fixture_validation_timeout_seconds <= 0:
            raise ValueError("fixture_validation_timeout_seconds must be greater than zero")
        self.progress_enabled = bool(self.config.get("progress_enabled", True))
        self.progress_log_interval = max(
            1, int(self.config.get("progress_log_interval", 10))
        )
        self.shadow_fallback_when_no_active = bool(
            self.config.get("shadow_fallback_when_no_active", False)
        )
        self.last_retrieval_pool_info: ToolRecord = {
            "tool_pool_mode": "empty",
            "active_tool_count": 0,
            "shadow_tool_count": 0,
            "disabled_tool_count": 0,
        }

        # Retrieve relevant tools with the MUSE experience embed_model, or load lazily if none is supplied.
        self.embed_model: Optional[SentenceTransformer] = embed_model
        self.embed_model_provider = embed_model_provider
        try:
            self.device = self.embed_model.device
        except Exception:
            self.device = "cpu"

        self.tool_embeddings: Optional[torch.Tensor] = None  # (N, D), ordered consistently with self.tools.
        self._tool_order: List[str] = []  # Tool names in tool_embeddings row order.
        self.embedding_model_name = self.config.get('embedding_model') or self._full_config.get('experience', {}).get('embedding_model', 'Alibaba-NLP/gte-Qwen2-1.5B-instruct')
        self.retrieve_top_k = self.config.get('retrieve_top_k', 3)
        self.retrieve_rough_k = self.config.get('retrieve_rough_k', 20)
        if self.embed_model is not None:
            self.logger.info(f"FunctionalToolsetManager using shared embedding model (no extra load).")
        self.agent_async_inference_fn = agent_async_inference_fn
        if self.agent_async_inference_fn is not None:
            self.logger.info(
                f"FunctionalToolsetManager using LLM for Tool metadata; deterministic_ast "
                "keeps executable source generation deterministic."
            )

        # Log the actual key parameter values to verify that configuration took effect.
        self.logger.info(
            f"[FunctionalToolsetManager Config] max_tools={self.max_tools:d}, prune_threshold={self.prune_threshold:.3f}, min_usage_for_prune={self.min_usage_for_prune:d}, min_inject_score={self.min_inject_score:.3f}, low_value_wrapper_min_inject_score={self.low_value_wrapper_min_inject_score:.3f}, utility_momentum={self.utility_momentum:.2f}, utility_update_mode={self.utility_update_mode}, dedup_similarity_threshold={self.config.get('dedup_similarity_threshold', 0.85):.2f}, include_zero_score_snippets={self.include_zero_score_snippets}, min_runtime_success_rate={self.min_runtime_success_rate:.3f}, min_runtime_uses_for_gate={self.min_runtime_uses_for_gate:d}",
        )

        # Initialize components
        self.extractor = CodeExtractor()
        self.analyzer = CodeAnalyzer()
        self.generator = ToolGenerator(
            agent_async_inference_fn=self.agent_async_inference_fn
        )
        self.operation_synthesizer = OperationToolSynthesizer()

        # Current toolset
        self.tools: Dict[str, ToolFunction] = {}
        self.code_snippets: List[CodeSnippet] = []
        # Independent deployment-test baseline. Training rollout and Static A/B
        # deliberately do not update this state.
        self.previous_test_task_scores: Dict[str, float] = {}
        self.trajectory_analysis_cache = TrajectoryAnalysisCache(
            max_entries=int(self.config.get("trajectory_analysis_cache_size", 4096))
        )
        self.selection_revision = 0
        self.dirty_revision = 0
        self.last_saved_revision = -1
        self._last_saved_path: Optional[str] = None

    def _mark_selection_dirty(self) -> None:
        self.selection_revision += 1
        self.dirty_revision += 1

    def analyze_trajectory(
        self,
        result: ToolRecord,
        env_schema_revision: str = "",
    ) -> TrajectoryAnalysis:
        env_type = self._toolset_env_payload().get("type", "")
        ir_adapter = get_tool_ir_adapter(env_type)

        def build(digest: str) -> TrajectoryAnalysis:
            graph = ir_adapter.extract_graph(result)
            code_snippets = tuple(
                code
                for code, _task_id in self.extractor.extract_code_from_trajectory(
                    result.get("trajectory", [])
                )
            )
            api_set = frozenset(
                api
                for code in code_snippets
                for api in self.analyzer.extract_api_calls(code)
            )
            source_spans = tuple(
                getattr(node, "source_span", None)
                for node in getattr(graph, "nodes", ())
                if getattr(node, "source_span", None) is not None
            )
            return TrajectoryAnalysis(
                digest=digest,
                code_snippets=code_snippets,
                operation_graph=graph,
                api_set=api_set,
                execution_outcomes=(bool(result.get("success", False)),),
                source_spans=source_spans,
            )

        schema_key = f"{env_type}:{env_schema_revision}"
        return self.trajectory_analysis_cache.analyze(result, schema_key, build)

    def _touch_tool(
        self,
        tool: ToolFunction,
        *,
        timestamp: Optional[str] = None,
    ) -> None:
        """Mark a material Tool mutation without changing its creation time."""
        if not getattr(tool, "created_at", ""):
            tool.created_at = timestamp or _utc_timestamp()
        tool.updated_at = timestamp or _utc_timestamp()
        self._mark_selection_dirty()


    def offload_to_cpu(self):
        if hasattr(self, "embed_model") and self.embed_model is not None:
            try:
                self.embed_model = self.embed_model.to("cpu")
            except Exception as e:
                self.logger.warning(f"Failed to offload toolset embed_model: {e}")
        if self.tool_embeddings is not None:
            self.tool_embeddings = self.tool_embeddings.to("cpu")

    def reload_to_gpu(self):
        if hasattr(self, "embed_model") and self.embed_model is not None:
            self.embed_model = self.embed_model.to(self.device)
        if self.tool_embeddings is not None:
            self.tool_embeddings = self.tool_embeddings.to(self.device)

    def _ensure_embed_model(self):
        """Adopt the shared embed_model if provided, otherwise load lazily. Reuse an instance with the same model name as MUSE experience to avoid duplicate loading."""
        if self.embed_model is not None:
            return
        if self.embed_model_provider is not None:
            self.embed_model = self.embed_model_provider()
            self.device = getattr(self.embed_model, "device", self.device)
            return
        if not _HAS_EMBED:
            return
        self.logger.info(f"Loading embedding model for toolset retrieval: {self.embedding_model_name}")
        device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        self.embed_model = SentenceTransformer(
            self.embedding_model_name,
            device=device,
            model_kwargs={"torch_dtype": torch.bfloat16, "trust_remote_code": True}
        )

    @staticmethod
    def tool_retrieval_document(tool: ToolFunction, name: str = "") -> str:
        retrieval_text = (getattr(tool, "retrieval_text", None) or "").strip()
        if retrieval_text:
            return retrieval_text
        when = (getattr(tool, "when_to_use", None) or "").strip()
        prefix = f"Scenario: {when}\n" if when else ""
        return f"{prefix}{name}: {tool.description}".strip()

    @staticmethod
    def score_profile_compatibility(query: str, tool: ToolFunction) -> Dict[str, float]:
        """Lightweight structured rerank; missing query evidence stays neutral."""
        text = " ".join(str(query or "").lower().replace("_", " ").split())
        profile = dict(getattr(tool, "retrieval_profile", {}) or {})
        apps = [str(value).lower() for value in profile.get("apps", [])]
        entities = [str(value).lower().replace("_", " ") for value in profile.get("entities", [])]
        inputs = [str(value).lower().replace("_", " ") for value in profile.get("required_inputs", [])]
        app_entity_values = [*apps, *entities]
        app_entity_score = 1.0 if any(value in text for value in app_entity_values) else 0.5
        input_output_score = 1.0 if any(value in text for value in inputs) else 0.5
        write_terms = ("send", "delete", "create", "update", "edit", "add", "remove", "post", "transfer", "share")
        read_terms = ("find", "look up", "lookup", "show", "list", "which", "what", "retrieve")
        asks_write = any(term in text for term in write_terms)
        asks_read = any(term in text for term in read_terms) and not asks_write
        side_effect = str(profile.get("side_effect", "none")).lower()
        has_effect = side_effect not in {"", "none"}
        if asks_write:
            effect_score = 1.0 if has_effect else 0.0
        elif asks_read:
            effect_score = 0.0 if has_effect else 1.0
        else:
            effect_score = 0.5
        return {
            "app_entity_score": app_entity_score,
            "input_output_score": input_output_score,
            "effect_score": effect_score,
        }

    @staticmethod
    def action_operation_compatible(query: str, tool: ToolFunction) -> bool:
        """Require recognized action intent to match an action Tool's operation family."""
        if str(getattr(tool, "tool_type", "analytical")).lower() != "action":
            return True
        query_families = canonical_operation_families(query)
        if not query_families:
            return True
        tool_families = set()
        for api_name in getattr(tool, "action_apis", []) or []:
            tool_families.update(
                canonical_operation_families(api_name.rsplit(".", 1)[-1])
            )
        if not tool_families:
            profile = dict(getattr(tool, "retrieval_profile", {}) or {})
            tool_families.update(
                canonical_operation_families(profile.get("intent", ""))
            )
            tool_families.update(
                canonical_operation_families(profile.get("side_effect", ""))
            )
        return not tool_families or bool(query_families & tool_families)

    def _build_tool_embeddings(self):
        """Build retrieval vectors from when_to_use + description, aligned with experience retrieval keys."""
        pairs, _pool_mode = self._retrieval_tools_items_current_env()
        if not pairs or not _HAS_EMBED:
            self.tool_embeddings = None
            self._tool_order = []
            return
        self._ensure_embed_model()
        texts = []
        self._tool_order = []
        for name, tool in pairs:
            self._tool_order.append(name)
            texts.append(self.tool_retrieval_document(tool, name))
        with torch.no_grad():
            embs = self.embed_model.encode(
                texts,
                convert_to_tensor=True,
                show_progress_bar=False,
                normalize_embeddings=True
            )
        self.tool_embeddings: torch.Tensor = embs

    def retrieve_relevant_tools(
        self,
        current_query: str,
        top_k: int = None,
        rough_k: int = None,
        *,
        query_embedding: Optional[torch.Tensor] = None,
        candidate_filter: Optional[Callable[[ToolFunction], bool]] = None,
    ) -> List[Tuple[str, ToolFunction]]:
        """
        Retrieve tools relevant to the current task query, aligned with MUSE experience_manager.retrieve.
        Two stages: coarse ranking by embedding similarity, then top_k selection.
        Consider only tools whose ``env`` matches the current runtime, such as appworld.
        """
        pool_scoped, _pool_mode = self._retrieval_tools_items_current_env()
        scoped = []
        for name, tool in pool_scoped:
            if candidate_filter is not None and not candidate_filter(tool):
                continue
            if self.action_operation_compatible(current_query, tool):
                scoped.append((name, tool))
        if not scoped:
            return []
        top_k = top_k if top_k is not None else self.retrieve_top_k
        rough_k = rough_k if rough_k is not None else self.retrieve_rough_k
        if not _HAS_EMBED or not current_query.strip():
            return scoped[:top_k]
        self._ensure_embed_model()
        pool_order = [name for name, _tool in pool_scoped]
        if self.tool_embeddings is None or self._tool_order != pool_order:
            self._build_tool_embeddings()
        if self.tool_embeddings is None:
            return scoped[:top_k]
        with torch.no_grad():
            query_vec = (
                query_embedding
                if query_embedding is not None
                else self.embed_model.encode(
                    current_query,
                    convert_to_tensor=True,
                    show_progress_bar=False,
                    normalize_embeddings=True,
                )
            ).to(self.tool_embeddings.device)
            scores = torch.sum(self.tool_embeddings * query_vec, dim=1)
            allowed_names = {name for name, _tool in scoped}
            for idx, name in enumerate(self._tool_order):
                if name not in allowed_names:
                    scores[idx] = float("-inf")
            k = min(rough_k, len(self._tool_order))
            _, rough_indices = torch.topk(scores, k=k)
            rough_indices = rough_indices.cpu().numpy()
        rescored = []
        for idx in rough_indices:
            name = self._tool_order[idx]
            if name not in allowed_names:
                continue
            tool = self.tools.get(name)
            if tool is None:
                continue
            compatibility = self.score_profile_compatibility(current_query, tool)
            semantic_score = float(scores[idx].item())
            final_score = (
                self.profile_semantic_weight * semantic_score
                + self.profile_app_entity_weight * compatibility["app_entity_score"]
                + self.profile_input_output_weight * compatibility["input_output_score"]
                + self.profile_effect_weight * compatibility["effect_score"]
            )
            rescored.append((final_score, idx))
        rescored.sort(key=lambda item: item[0], reverse=True)
        out = []
        for _final_score, idx in rescored[:top_k]:
            name = self._tool_order[idx]
            if name in self.tools:
                out.append((name, self.tools[name]))
        return out

    def _is_low_value_wrapper_tool(self, tool: ToolFunction) -> bool:
        """
        Identify low-value thin wrappers that can pollute prompts.

        Do not reject them during static validation, since some tasks require api_docs or supervisor.
        Apply a higher injection threshold to keep them from persistently occupying context.
        """
        api_calls = set(self.analyzer.extract_api_calls(getattr(tool, "code", "") or ""))
        if not api_calls:
            return False

        api_docs_calls = {
            "apis.api_docs.show_api_descriptions",
            "apis.api_docs.show_app_descriptions",
            "apis.api_docs.show_api_doc",
        }
        if api_calls <= api_docs_calls:
            return True
        if api_calls == {"apis.supervisor.show_account_passwords"}:
            return True
        return False

    def filter_by_score(self, tools: List[Tuple[str, ToolFunction]]) -> List[Tuple[str, ToolFunction]]:
        """
        [FunctionalToolsetManager] Score-gated filtering.
        - Standard retrieval already restricts results to active Tools.
        - All active Tools share min_inject_score, without a permanent lower threshold selected by task_use_count.
        - Thin api_docs / supervisor wrappers require a higher injection threshold.

        Args:
            tools: Retrieved list of (name, ToolFunction) pairs.
        Returns:
            Filtered tool list.
        """
        filtered = []
        for name, tool in tools:
            runtime_use_count = getattr(tool, "runtime_use_count", 0)
            runtime_success_rate = getattr(tool, "runtime_success_rate", 0.0)
            if (
                runtime_use_count >= self.min_runtime_uses_for_gate
                and runtime_success_rate < self.min_runtime_success_rate
            ):
                tool.lifecycle = "shadow"
                tool.lifecycle_reason = "runtime_success_gate_failed"
                self._touch_tool(tool)
                self.tool_embeddings = None
                self._tool_order = []
                self.logger.debug(
                    f"[Runtime Gate] Blocked tool '{name}': runtime_success_rate={runtime_success_rate:.3f} < {self.min_runtime_success_rate:.3f} (runtime_use_count={runtime_use_count:d})",
                )
                continue

            score = float(getattr(tool, "score", 0.0))
            task_use_count = int(getattr(tool, "task_use_count", 0))
            required_score = self.min_inject_score
            gate_name = "Active Score Gate"

            if (
                self._is_low_value_wrapper_tool(tool)
                and getattr(tool, "tool_type", "analytical") != "reference"
            ):
                required_score = max(required_score, self.low_value_wrapper_min_inject_score)
                gate_name = "Low-Value Wrapper Gate"

            if score >= required_score:
                filtered.append((name, tool))
            else:
                self.logger.debug(
                    f"[{gate_name}] Blocked tool '{name}': score={score:.3f} < {required_score:.3f} (task_use_count={task_use_count:d}, runtime_success_rate={runtime_success_rate:.3f}, runtime_use_count={runtime_use_count:d})",
                )
        return filtered



    @staticmethod
    def _first_function_name(tool_code: str) -> Optional[str]:
        try:
            tree = ast.parse(tool_code)
        except SyntaxError:
            return None

        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                return node.name
        return None

    @staticmethod
    def _rename_tool_function(tool_code: str, expected_name: str) -> str:
        old_name = FunctionalToolsetManager._first_function_name(tool_code)
        if not old_name or old_name == expected_name:
            return tool_code

        return re.sub(
            rf"(^\s*def\s+){re.escape(old_name)}(\s*\()",
            rf"\1{expected_name}\2",
            tool_code,
            count=1,
            flags=re.MULTILINE,
        )

    @staticmethod
    def _core_api_set(api_calls: Set[str]) -> Set[str]:
        support_apis = {
            "apis.supervisor.show_account_passwords",
            "apis.api_docs.show_api_descriptions",
            "apis.api_docs.show_app_descriptions",
            "apis.api_docs.show_api_doc",
        }
        return {api for api in api_calls if api not in support_apis}

    @classmethod
    def _core_api_sequence(
        cls,
        api_calls: Sequence[str],
        tool_type: str = "analytical",
    ) -> Tuple[str, ...]:
        """Return the ordered business API sequence used by pre-A/B dedup.

        Credential and documentation lookups are support calls for auth,
        analytical, and action tools.  They should not split one business
        operation into several validation candidates.  For reference tools,
        however, documentation lookup is the business operation itself.
        """
        sequence = tuple(api_calls or ())
        if tool_type == "reference":
            return sequence
        core = cls._core_api_set(set(sequence))
        filtered = tuple(api for api in sequence if api in core)
        return filtered or sequence

    @staticmethod
    def _freeze_operation_value(value: OperationValue) -> OperationValue:
        if isinstance(value, dict):
            return tuple(sorted(
                (
                    key,
                    FunctionalToolsetManager._freeze_operation_value(item),
                )
                for key, item in value.items()
            ))
        if isinstance(value, (list, tuple)):
            return tuple(
                FunctionalToolsetManager._freeze_operation_value(item)
                for item in value
            )
        if isinstance(value, (set, frozenset)):
            return tuple(sorted(
                FunctionalToolsetManager._freeze_operation_value(item)
                for item in value
            ))
        if value == "constant":
            return "task_input"
        return value

    @classmethod
    def _operation_family_signature(
        cls,
        signature: OperationValue,
        tool_type: str = "analytical",
    ) -> Tuple[OperationValue, ...]:
        """Compress mined IR into business semantics for pre-A/B dedup.

        The full IR is still stored on the Tool and remains available for
        synthesis validation.  This family signature is deliberately narrower:
        it ignores generated-code packaging such as return statements,
        defensive validation, field unpacking, dependency node numbers, and
        container plumbing.  Operations that change the result or side effect
        remain distinct.
        """
        if tool_type == "auth":
            return ()

        ignored_kinds = {
            "api_auth",
            "api_read",
            "api_action",
            "return",
            "validate",
            "field_extract",
            "container_append",
            "container_extend",
            "container_update",
        }
        kind_only = {"paginate"}
        if tool_type == "action":
            # Repeating a mutation is materially different from one mutation.
            kind_only.add("iterate")
        else:
            ignored_kinds.add("iterate")

        family: List[OperationValue] = []
        for node in signature or ():
            if not isinstance(node, (list, tuple)) or not node:
                continue
            kind = str(node[0])
            if kind in ignored_kinds:
                continue
            if kind in kind_only:
                family.append((kind,))
                continue
            semantic_key = node[1] if len(node) > 1 else ()
            family.append((
                kind,
                cls._freeze_operation_value(semantic_key),
            ))
        return tuple(family)

    def _tool_business_family(
        self,
        tool: ToolFunction,
        operation_signature: Optional[OperationValue] = None,
    ) -> Tuple[OperationValue, ...]:
        tool_type = (getattr(tool, "tool_type", None) or "analytical").lower()
        api_sequence = self._core_api_sequence(
            self.analyzer.extract_api_calls(tool.code),
            tool_type=tool_type,
        )
        signature = (
            operation_signature
            or getattr(tool, "mined_operation_signature", None)
            or []
        )
        return (
            tool_type,
            api_sequence,
            self._operation_family_signature(signature, tool_type=tool_type),
        )

    def _api_sets_semantically_comparable(self, left: Set[str], right: Set[str]) -> bool:
        """
        Gate embedding dedup by API overlap. Support APIs such as api_docs and
        supervisor credentials should not make unrelated app workflows collapse.
        """
        left = set(left or set())
        right = set(right or set())
        if not left or not right:
            return True
        if left == right:
            return True

        left_core = self._core_api_set(left)
        right_core = self._core_api_set(right)
        if left_core and right_core:
            return bool(left_core & right_core)

        return bool(left & right)

    def _tool_call_names_from_code(self, code: str, tool_names: Set[str]) -> Set[str]:
        used: Set[str] = set()
        if not code or not tool_names:
            return used

        try:
            tree = ast.parse(code)
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    if node.func.id in tool_names:
                        used.add(node.func.id)
            return used
        except SyntaxError:
            pass

        pattern = re.compile(r"\b(tool_\w+)\s*\(")
        for line in code.splitlines():
            if line.strip().startswith("def "):
                continue
            for match in pattern.finditer(line):
                name = match.group(1)
                if name in tool_names:
                    used.add(name)
        return used


    @staticmethod
    def _has_task_specific_default(func: ast.FunctionDef) -> bool:
        defaults = list(func.args.defaults) + [
            kw.default for kw in func.args.kw_defaults if kw.default is not None
        ]
        for default in defaults:
            if isinstance(default, ast.Constant):
                if isinstance(default.value, str) and default.value.strip():
                    return True
            elif isinstance(default, (ast.List, ast.Tuple, ast.Dict, ast.Set)):
                return True
        return False

    @staticmethod
    def _check_api_typo_in_func(func: ast.FunctionDef) -> Optional[str]:
        """
        Detect api_xxx typos that should be apis.xxx.
        LLMs often generate api_spotify instead of apis.spotify, causing NameError.
        Parameter names such as api_supervisor=apis.supervisor are valid.
        """
        param_names = {arg.arg for arg in func.args.args}
        typo_pattern = re.compile(r"^api_[a-zA-Z0-9_]+$")

        def check_subtree(node: ast.AST, params: Set[str]) -> Optional[str]:
            if isinstance(node, ast.FunctionDef):
                # Nested functions: check recursively without inheriting the current params.
                err = FunctionalToolsetManager._check_api_typo_in_func(node)
                return err
            if isinstance(node, ast.Name):
                if typo_pattern.match(node.id) and node.id not in params:
                    return (
                        f"Undefined name '{node.id}' (typo? should be 'apis.{node.id[4:]}')"
                    )
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                vid = node.value.id
                if typo_pattern.match(vid) and vid not in params:
                    return (
                        f"Undefined name '{vid}' (typo? should be 'apis.{vid[4:]}')"
                    )
            for child in ast.iter_child_nodes(node):
                err = check_subtree(child, params)
                if err:
                    return err
            return None

        for stmt in func.body:
            err = check_subtree(stmt, param_names)
            if err:
                return err
        return None

    @staticmethod
    def validate_tool_quality(
        tool_code: str,
        max_stmts: int = 40,
        max_func_defs: int = 2,
        expected_name: Optional[str] = None,
    ) -> Tuple[bool, str]:
        """
        [FunctionalToolsetManager] Statically validate tool code quality.
        Filter syntax errors, excessively long or hardcoded tools, and common typos.

        Excessive length criteria:
        - Effective statement count > max_stmts: potentially extensive task-specific hardcoding.
        - Function definition count > max_func_defs: each tool should encapsulate one operation primitive.

        Returns:
            (is_valid, reason): Validation result and explanation.
        """
        # 1. Validate AST syntax.
        try:
            tree = ast.parse(tool_code)
        except SyntaxError as e:
            return False, f"SyntaxError: {e}"

        # 2. Require at least one function definition.
        func_defs = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]
        if not func_defs:
            return False, "No function definition found"

        func = func_defs[0]

        if expected_name and func.name != expected_name:
            return False, f"Function name mismatch: {func.name} != {expected_name}"

        # 2b. Detect api_xxx typos (api_spotify should be apis.spotify).
        typo_err = FunctionalToolsetManager._check_api_typo_in_func(func)
        if typo_err:
            return False, typo_err

        if FunctionalToolsetManager._has_task_specific_default(func):
            return False, "Task-specific literal defaults are not allowed"

        forbidden_imports = [
            r"^\s*from\s+(supervisor|spotify|venmo|gmail|phone|file_system)\s+import\b",
            r"^\s*import\s+(supervisor|spotify|venmo|gmail|phone|file_system)\b",
        ]
        for pat in forbidden_imports:
            if re.search(pat, tool_code, flags=re.MULTILINE):
                return False, f"Forbidden direct app import: {pat}"

        hardcoded_patterns = [
            r"[\w\.-]+@[\w\.-]+\.\w+",
            r"~/|/home/|/data\d?/",
        ]
        for pat in hardcoded_patterns:
            if re.search(pat, tool_code, flags=re.IGNORECASE):
                return False, f"Task-specific hardcoded literal matched: {pat}"

        # 3. Excessive function definitions suggest that a tool file encapsulates an entire workflow instead of a primitive.
        if len(func_defs) > max_func_defs:
            return False, (
                f"Too many function definitions: {len(func_defs)} (max={max_func_defs}). "
                f"A tool should encapsulate a single reusable operation."
            )

        # 4. Count effective statements, excluding docstrings, to detect excessive length.
        meaningful_stmts = []
        for stmt in func.body:
            if isinstance(stmt, ast.Expr) \
               and isinstance(getattr(stmt, 'value', None), ast.Constant) \
               and isinstance(stmt.value.value, str):
                continue
            meaningful_stmts.append(stmt)

        if len(meaningful_stmts) > max_stmts:
            return False, (
                f"Tool too long: {len(meaningful_stmts)} statements (max={max_stmts}). "
                f"Likely contains hardcoded task-specific logic."
            )

        return True, "OK"

    async def propose_new_tools(self, train_trajs_dict: Dict[str, List[Dict]]) -> List[ToolRecord]:
        """
        [Phase 1: Propose]
        Propose candidate tools from rollout trajectories without directly committing them.

        Returns:
            List[Dict]: Each item contains:
                - tool_id / source_task_id / initial_score
                - tool_name / tool_obj
        """
        self.logger.info(f"[Toolset] Proposing cross-task Operation IR candidates (no commit)...")
        self.logger.info(f"[Toolset][1/6] Collecting rollout trajectories")
        self.code_snippets = []
        candidates: List[ToolRecord] = []
        existing = dict(self.tools)
        flat_results: List[ToolRecord] = []
        graphs: List[OperationGraph] = []
        empty_tasks = 0
        for task_id, results in train_trajs_dict.items():
            if not results:
                empty_tasks += 1
                continue
            for index, raw_result in enumerate(results):
                result = dict(raw_result)
                result["task_id"] = str(result.get("task_id") or task_id)
                result["rollout_uid"] = str(
                    result.get("rollout_uid") or f"{task_id}:{index}"
                )
                result.setdefault(
                    "task_query",
                    result.get("query", result.get("question", "")),
                )
                flat_results.append(result)
                analysis = self.analyze_trajectory(result)
                graphs.append(analysis.operation_graph)
                if self.include_zero_score_snippets or float(result.get("score", 0.0)) > 0.0:
                    self.code_snippets.extend(
                        CodeSnippet(
                            code=code,
                            frequency=1,
                            success_count=1 if result.get("success", False) else 0,
                            task_ids={str(task_id)},
                            context="",
                        )
                        for code in analysis.code_snippets
                    )

        env_type = self._toolset_env_payload().get("type", "")
        self.logger.info(
            f'[Toolset][2/6] Extracting operation graphs from {len(flat_results):d} trajectories',
        )
        self.logger.info(f"[Toolset][3/6] Mining repeated cross-task subgraphs")
        patterns = mine_repeated_operation_subgraphs(
            graphs,
            min_task_support=self.min_cross_task_support,
            min_ir_nodes=self.min_ir_nodes,
            max_ir_nodes=self.max_ir_nodes,
        )
        self.logger.info(
            f'[Toolset][4/6] Synthesizing {len(patterns):d} source-anchored patterns',
        )
        stat = Counter()
        samples: Dict[str, List[str]] = defaultdict(list)
        synthesis_records: List[ToolRecord] = []
        pattern_progress = tqdm(
            patterns,
            desc="Tool pattern synthesis",
            unit="pattern",
            disable=not self.progress_enabled,
        )
        for pattern_index, pattern in enumerate(pattern_progress, start=1):
            label = " -> ".join(pattern.operation_kinds)
            pattern_progress.set_postfix(
                accepted=len(candidates),
                rejected=sum(stat.values()) - stat.get("accepted", 0),
            )
            if pattern_index % self.progress_log_interval == 0:
                self.logger.info(
                    f'[Toolset] Pattern checkpoint {pattern_index:d}/{len(patterns):d} | accepted={len(candidates):d} | stats={dict(stat)}',
                )
            profile = build_retrieval_profile(pattern)
            coverage = validate_source_query_coverage(profile, pattern.source_queries)
            source_success_rate = pattern.local_success_rate
            credit_source = "local_execution"
            if source_success_rate is None:
                credit_source = "task_outcome_fallback"
                source_success_rate = (
                    sum(
                        1
                        for occurrence in pattern.occurrences
                        if graphs[occurrence.graph_index].success
                    )
                    / len(pattern.occurrences)
                )
            if source_success_rate < self.min_local_execution_success_rate:
                stat["source_success_reject"] += 1
                samples["source_success_reject"].append(
                    f"{label} ({credit_source}={source_success_rate:.3f})"
                )
                continue
            if self.require_source_query_coverage and not coverage.validated:
                stat["source_query_coverage_reject"] += 1
                samples["source_query_coverage_reject"].append(
                    f"{label} ({'; '.join(coverage.failure_reasons)})"
                )
                continue

            deterministic_synthesis = (
                isinstance(self.generator, ToolGenerator)
                and self.source_synthesis_mode == "deterministic_ast"
            )
            synthesis_result = None
            try:
                if deterministic_synthesis:
                    function_name = render_tool_name(
                        profile,
                        pattern.api_names,
                        pattern.source_queries,
                    )
                    synthesis_result = self.operation_synthesizer.synthesize(
                        pattern,
                        graphs,
                        function_name=function_name,
                    )
                    synthesis_records.append({
                        "pattern": label,
                        "ok": synthesis_result.ok,
                        "reason": synthesis_result.reason,
                        "representative_rollout_uid": (
                            synthesis_result.representative_rollout_uid
                        ),
                        "source_statement_count": (
                            synthesis_result.source_statement_count
                        ),
                        "parameters": list(synthesis_result.parameters),
                        "parameterizations": [
                            dataclasses.asdict(item)
                            for item in synthesis_result.parameterizations
                        ],
                        "structural_constants": [
                            {
                                "field": field_name,
                                "value": value,
                            }
                            for field_name, value
                            in synthesis_result.structural_constants
                        ],
                        "details": synthesis_result.details,
                    })
                    if not synthesis_result.ok:
                        stat["source_recovery_reject"] += 1
                        samples["source_recovery_reject"].append(
                            f"{label} ({synthesis_result.reason})"
                        )
                        continue
                    tool = ToolFunction(
                        name=function_name,
                        code=synthesis_result.code,
                        description=profile.intent,
                        parameters=list(synthesis_result.parameters),
                        usage_count=len(pattern.occurrences),
                        success_rate=source_success_rate,
                        score=pattern.mean_score,
                        when_to_use=render_when_to_use(profile),
                        env=self._toolset_env_payload(),
                        source_task_ids=list(pattern.task_ids),
                        mined_api_sequence=list(pattern.api_names),
                        tool_type=pattern.tool_type,
                    )
                else:
                    tool = await self.generator.generate_tool_for_operation_pattern(
                        pattern, graphs, self._toolset_env_payload()
                    )
            except Exception as exc:
                stat["pattern_exception"] += 1
                samples["pattern_exception"].append(
                    f"{label} ({type(exc).__name__}: {exc})"
                )
                self.logger.warning(
                    f'[Toolset] [Propose-Reject/pattern_exception] sequence={label}: {type(exc).__name__}: {exc}',
                )
                continue
            if not tool:
                stat["llm_no_tool"] += 1
                samples["llm_no_tool"].append(label)
                continue

            profile = finalize_retrieval_profile(
                profile,
                parameters=tool.parameters,
            )
            if deterministic_synthesis:
                semantic_name = render_tool_name(
                    profile,
                    pattern.api_names,
                    pattern.source_queries,
                )
                tool = dataclasses.replace(
                    tool,
                    name=semantic_name,
                    code=self._rename_tool_function(tool.code, semantic_name),
                )
            tool.retrieval_profile = profile.to_dict()
            tool.retrieval_text = render_retrieval_text(profile)
            tool.when_to_use = render_when_to_use(profile)
            tool.source_query_coverage = coverage.to_dict()
            tool.mined_operation_signature = list(pattern.canonical_signature)
            tool.tool_type = pattern.tool_type
            self._touch_tool(tool)
            if tool.success_rate < self.min_success_rate:
                stat["source_success_reject"] += 1
                samples["source_success_reject"].append(label)
                continue

            is_valid, reason = self.validate_tool_quality(tool.code)
            if not is_valid:
                stat["static_reject"] += 1
                samples["static_reject"].append(f"{label} ({reason})")
                continue
            operation_validation = validate_operation_pattern_tool(
                tool.code,
                pattern,
                max_code_chars=self.max_tool_code_chars,
                max_statements=self.max_tool_statements,
            )
            repair_tool = (
                None
                if deterministic_synthesis
                else getattr(
                    self.generator, "repair_tool_for_operation_pattern", None
                )
            )
            if (
                not operation_validation.ok
                and operation_validation.stage != "semantic_ast"
                and self.generation_repair_attempts > 0
                and callable(repair_tool)
            ):
                repaired_tool = await repair_tool(tool, pattern, operation_validation)
                if repaired_tool is not None:
                    repaired_quality, repaired_reason = self.validate_tool_quality(
                        repaired_tool.code
                    )
                    if repaired_quality:
                        repaired_validation = validate_operation_pattern_tool(
                            repaired_tool.code,
                            pattern,
                            max_code_chars=self.max_tool_code_chars,
                            max_statements=self.max_tool_statements,
                        )
                        tool = repaired_tool
                        operation_validation = repaired_validation
                    else:
                        operation_validation = operation_validation._replace(
                            reason=(
                                f"{operation_validation.reason}; repaired code "
                                f"failed quality validation: {repaired_reason}"
                            )
                        )
            if not operation_validation.ok:
                stat["operation_ir_reject"] += 1
                samples["operation_ir_reject"].append(
                    f"{label} ({operation_validation.stage}: "
                    f"{operation_validation.reason})"
                )
                self.logger.info(
                    f'[Toolset] [Propose-Reject/{operation_validation.stage}] sequence={label}: {operation_validation.reason}',
                )
                continue

            execution_validation = None
            failed_occurrence = None
            for occurrence in tqdm(
                pattern.occurrences,
                desc="Tool candidate verification",
                unit="occurrence",
                leave=False,
                disable=not self.progress_enabled,
            ):
                response_schemas = tuple(
                    graphs[occurrence.graph_index].nodes[node_id].response_schema
                    for node_id in occurrence.node_ids
                    if graphs[occurrence.graph_index].nodes[node_id].api_name
                )
                execution_validation = validate_pattern_tool(
                    tool.code,
                    pattern.api_names,
                    response_schemas=response_schemas,
                    require_fixture_execution=self.require_fixture_validation,
                    fixture_timeout_seconds=self.fixture_validation_timeout_seconds,
                )
                if not execution_validation.ok:
                    failed_occurrence = occurrence
                    break
            if execution_validation is None or not execution_validation.ok:
                stat["execution_reject"] += 1
                samples["execution_reject"].append(
                    f"{label} ({execution_validation.stage}: {execution_validation.reason})"
                )
                self.logger.info(
                    f"[Toolset] [Propose-Reject/{execution_validation.stage}] sequence={label} occurrence={getattr(failed_occurrence, 'rollout_uid', 'unknown')}: {execution_validation.reason}",
                )
                continue

            sig = self._tool_signature(tool)
            duplicate_name = next((
                name for name, existing_tool in existing.items()
                if self._tool_signature(existing_tool) == sig
            ), None)
            if duplicate_name is not None:
                stat["duplicate_sig"] += 1
                samples["duplicate_sig"].append(f"{label}~{duplicate_name}")
                continue

            candidate_tool_name = tool.name
            used_names = set(existing) | {candidate["tool_name"] for candidate in candidates}
            if candidate_tool_name in used_names:
                base_name = candidate_tool_name
                suffix = 1
                while f"{base_name}_{suffix}" in used_names:
                    suffix += 1
                candidate_tool_name = f"{base_name}_{suffix}"
            normalized_tool_code = self._rename_tool_function(tool.code, candidate_tool_name)
            tool_obj = dataclasses.replace(
                tool,
                name=candidate_tool_name,
                code=normalized_tool_code,
                score=pattern.mean_score,
                source_task_ids=list(pattern.task_ids),
                mined_api_sequence=list(pattern.api_names),
                tool_type=pattern.tool_type,
                apps=sorted({
                    api.split(".")[1]
                    for api in pattern.api_names
                    if api.startswith("apis.") and len(api.split(".")) > 2
                    and api.split(".")[1] not in {"api_docs", "supervisor"}
                }),
                reference_apis=[
                    api for api in pattern.api_names if classify_api(api) == "reference"
                ],
                auth_apis=[
                    api for api in pattern.api_names if classify_api(api) == "auth"
                ],
                read_apis=[
                    api for api in pattern.api_names if classify_api(api) == "read"
                ],
                action_apis=[
                    api for api in pattern.api_names if classify_api(api) == "action"
                ],
                validation_level="recorded_schema_replay",
                mined_operation_signature=list(pattern.canonical_signature),
                retrieval_profile=profile.to_dict(),
                retrieval_text=render_retrieval_text(profile),
                source_query_coverage=coverage.to_dict(),
            )
            self._synchronize_tool_api_roles(tool_obj)
            source_task_ids = list(pattern.task_ids)
            candidates.append({
                "tool_id": uuid.uuid4().hex,
                "source_task_id": source_task_ids[0],
                "source_task_ids": source_task_ids,
                "mined_api_sequence": list(pattern.api_names),
                "mined_operation_signature": list(pattern.canonical_signature),
                "cross_task_support": pattern.task_support,
                "tool_name": candidate_tool_name,
                "tool_obj": tool_obj,
                "initial_score": pattern.mean_score,
                "time_created": time.strftime("%Y-%m-%d %H:%M:%S"),
                "synthesis": (
                    synthesis_records[-1]
                    if deterministic_synthesis and synthesis_records
                    else None
                ),
            })
            existing[candidate_tool_name] = tool_obj
            stat["accepted"] += 1
        parse_errors = sum(len(graph.parse_errors) for graph in graphs)
        self.logger.info(f"[Toolset][5/6] Finalizing validation and deduplication")
        self.logger.info(
            f'[Toolset] Cross-task propose summary | tasks={len(train_trajs_dict):d}, trajectories={len(flat_results):d}, graphs={len(graphs):d}, patterns={len(patterns):d}, candidates={len(candidates):d}, empty_tasks={empty_tasks:d}, parse_errors={parse_errors:d}, stats={dict(stat)}, sample={ {key: values[:5] for key, values in samples.items()}}',
        )
        self.last_proposal_report = {
            "environment": self._toolset_env_payload(),
            "task_count": len(train_trajs_dict),
            "trajectory_count": len(flat_results),
            "graph_count": len(graphs),
            "pattern_count": len(patterns),
            "candidate_count": len(candidates),
            "empty_task_count": empty_tasks,
            "parse_error_count": parse_errors,
            "statistics": dict(stat),
            "rejection_samples": {
                key: list(values) for key, values in samples.items()
            },
            "synthesis_records": synthesis_records,
            "candidates": [
                {
                    "tool_id": candidate["tool_id"],
                    "tool_name": candidate["tool_name"],
                    "tool_type": candidate["tool_obj"].tool_type,
                    "source_task_ids": candidate["source_task_ids"],
                    "cross_task_support": candidate["cross_task_support"],
                    "mined_api_sequence": candidate["mined_api_sequence"],
                    "mined_operation_signature": candidate[
                        "mined_operation_signature"
                    ],
                    "when_to_use": candidate["tool_obj"].when_to_use,
                    "retrieval_profile": candidate["tool_obj"].retrieval_profile,
                    "source_query_coverage": candidate[
                        "tool_obj"
                    ].source_query_coverage,
                    "code": candidate["tool_obj"].code,
                }
                for candidate in candidates
            ],
        }
        self.logger.info(
            f'[Toolset][6/6] Proposal complete: {len(candidates):d} candidate(s)',
        )
        return candidates

    def dedup_candidates(self, candidates: List[ToolRecord]) -> List[ToolRecord]:
        """
        [Pre-Verify Dedup] Deduplicate by business operation family before A/B validation.

        Text embeddings suit retrieval but cannot reliably determine whether two candidates represent
        the same executable operation: differences in source queries or code wrappers can yield
        low text similarity for the same business operation. Apply deterministic tool types, ordered core APIs,
        and business IR, retaining the candidate with the highest initial_score in each family.
        """
        if len(candidates) <= 1:
            return candidates

        # Business-family equality is independent of text-similarity thresholds.
        candidates_sorted = sorted(
            candidates,
            key=lambda candidate: candidate.get("initial_score", 0.0),
            reverse=True,
        )
        return self._dedup_candidates_by_api(candidates_sorted)

    def _dedup_candidates_by_api(self, candidates_sorted: List[ToolRecord]) -> List[ToolRecord]:
        """Deduplicate A/B candidates deterministically by business operation family."""
        seen_families: Set[Tuple[OperationValue, ...]] = set()
        # Also collect business families of existing tools.
        for _, tool in self.tools.items():
            seen_families.add(self._tool_business_family(tool))

        kept = []
        for c in candidates_sorted:
            operation_signature = (
                c.get("mined_operation_signature")
                or getattr(c["tool_obj"], "mined_operation_signature", None)
                or []
            )
            family = self._tool_business_family(
                c["tool_obj"],
                operation_signature,
            )
            api_sequence = family[1]
            if api_sequence and family in seen_families:
                self.logger.info(
                    f"[Pre-Verify Dedup/Family] Dropping '{c['tool_name']}': same business operation family as an earlier candidate or existing tool",
                )
                continue
            seen_families.add(family)
            kept.append(c)

        self.logger.info(
            f"[Pre-Verify Dedup/Family] {len(candidates_sorted):d} candidates -> {len({self._tool_business_family(candidate['tool_obj'], candidate.get('mined_operation_signature')) for candidate in candidates_sorted}):d} business families -> {len(kept):d} unique",
        )
        return kept

    def register_candidate(self, cand: ToolRecord) -> bool:
        """Persist a statically valid candidate before controlled A/B."""
        tool_obj = cand["tool_obj"]
        self._synchronize_tool_api_roles(tool_obj)
        if not getattr(tool_obj, "env", None) or not self._normalize_env_tag(tool_obj.env):
            tool_obj.env = dict(self._toolset_env_payload())

        tool_obj.code = self._rename_tool_function(tool_obj.code, tool_obj.name)
        is_valid, reason = self.validate_tool_quality(tool_obj.code, expected_name=tool_obj.name)
        if not is_valid:
            self.logger.warning(
                f'[Toolset] [Candidate-Reject/Static] {tool_obj.name}: {reason}',
            )
            return False

        tool_obj.lifecycle = "candidate"
        tool_obj.lifecycle_reason = "static_validation_passed"
        self._touch_tool(tool_obj)
        self.tools[tool_obj.name] = tool_obj
        self.tool_embeddings = None
        self._tool_order = []
        return True

    def _synchronize_tool_api_roles(self, tool: ToolFunction) -> None:
        """Make persisted Tool role metadata authoritative from executable API calls."""
        api_calls = list(dict.fromkeys(self.analyzer.extract_api_calls(tool.code or "")))
        if not api_calls:
            return
        roles = [classify_api(api) for api in api_calls]
        tool.reference_apis = [
            api for api in api_calls if classify_api(api) == "reference"
        ]
        tool.auth_apis = [api for api in api_calls if classify_api(api) == "auth"]
        tool.read_apis = [api for api in api_calls if classify_api(api) == "read"]
        tool.action_apis = [api for api in api_calls if classify_api(api) == "action"]
        if "action" in roles:
            tool.tool_type = "action"
        elif roles and all(role == "auth" for role in roles):
            tool.tool_type = "auth"
        elif roles and all(role == "reference" for role in roles):
            tool.tool_type = "reference"
        else:
            tool.tool_type = "analytical"

    def apply_static_ab_outcome(
        self,
        cand: ToolRecord,
        *,
        outcome: str,
        initial_score: Optional[float] = None,
    ) -> bool:
        """Retain a valid Tool and let controlled A/B choose its lifecycle."""
        tool_obj = cand["tool_obj"]
        if tool_obj.name not in self.tools and not self.register_candidate(cand):
            return False
        if initial_score is not None:
            tool_obj.score = float(initial_score)
        normalized = str(outcome).lower()
        if normalized == "negative":
            tool_obj.lifecycle = "disabled"
            tool_obj.lifecycle_reason = "static_ab_negative"
        elif normalized == "neutral":
            tool_obj.lifecycle = "shadow"
            tool_obj.lifecycle_reason = "static_ab_neutral"
        elif normalized == "positive":
            if getattr(tool_obj, "tool_type", "analytical") == "action":
                tool_obj.lifecycle = "shadow"
                tool_obj.lifecycle_reason = (
                    "static_ab_positive_awaiting_execution_evidence"
                )
            else:
                tool_obj.lifecycle = "active"
                tool_obj.lifecycle_reason = "static_ab_positive"
        else:
            raise ValueError(f"unknown static A/B outcome: {outcome!r}")
        self._touch_tool(tool_obj)
        self.tools[tool_obj.name] = tool_obj
        self.tool_embeddings = None
        self._tool_order = []
        if normalized == "positive" and tool_obj.lifecycle == "shadow":
            self.maybe_activate_tool(tool_obj.name)
        return True

    def maybe_activate_tool(self, tool_name: str) -> bool:
        """Promote a shadow Tool only after type-specific execution evidence."""
        tool = self.tools.get(tool_name)
        if tool is None or getattr(tool, "lifecycle", "shadow") != "shadow":
            return False
        ab_count = int(getattr(tool, "static_ab_count", 0))
        if ab_count <= 0:
            return False
        average_gain = float(getattr(tool, "static_ab_gain_sum", 0.0)) / ab_count
        called_tasks = len(set(getattr(tool, "validation_task_ids", []) or []))
        successes = int(getattr(tool, "execution_success_count", 0))
        failures = int(getattr(tool, "execution_failure_count", 0))
        tool_type = getattr(tool, "tool_type", "analytical")
        if tool_type == "reference":
            eligible = (
                called_tasks >= int(self.config.get("reference_min_called_tasks", 1))
                and successes >= int(self.config.get("reference_min_successful_rollouts", 1))
                and average_gain > 0.0
            )
        elif tool_type == "action":
            eligible = (
                called_tasks >= int(self.config.get("action_min_called_tasks", 2))
                and successes >= int(self.config.get("action_min_successful_rollouts", 2))
                and average_gain > 0.0
                and failures == 0
            )
        else:
            eligible = (
                called_tasks >= int(self.config.get("analytical_min_called_tasks", 1))
                and successes >= int(self.config.get("analytical_min_successful_rollouts", 1))
                and average_gain >= 0.0
            )
        if not eligible:
            max_exposures = int(self.config.get("max_shadow_exposures", 20))
            if (
                int(getattr(tool, "shadow_exposure_count", 0)) >= max_exposures
                and int(getattr(tool, "call_count", 0)) == 0
            ):
                tool.lifecycle_reason = "shadow_ab_exhausted_without_call"
                self._touch_tool(tool)
            return False
        tool.lifecycle = "active"
        tool.lifecycle_reason = "type_specific_shadow_evidence_passed"
        self._touch_tool(tool)
        self.tool_embeddings = None
        self._tool_order = []
        return True

    def commit_tool(self, cand: ToolRecord, initial_score: Optional[float] = None):
        """Compatibility wrapper for a positively admitted A/B candidate."""
        if not self.apply_static_ab_outcome(
            cand,
            outcome="positive",
            initial_score=initial_score,
        ):
            return
        tool_obj = cand["tool_obj"]
        self.logger.info(
            f'✅ [Committed] Tool Added | Init Score: {tool_obj.score:.2f} | {tool_obj.name}'
        )


    def get_shadow_validation_candidates(self) -> List[ToolRecord]:
        """Materialize unexpired shadow Tools for another controlled Static A/B round."""
        max_exposures = int(self.config.get("max_shadow_exposures", 20))
        candidates: List[ToolRecord] = []
        for name, tool in self.tools.items():
            if getattr(tool, "lifecycle", "shadow") not in {"candidate", "shadow"}:
                continue
            if int(getattr(tool, "shadow_exposure_count", 0)) >= max_exposures:
                continue
            source_task_ids = list(getattr(tool, "source_task_ids", []) or [])
            if not source_task_ids:
                continue
            candidates.append({
                "tool_id": f"revalidate_{name}",
                "source_task_id": source_task_ids[0],
                "source_task_ids": source_task_ids,
                "mined_api_sequence": list(getattr(tool, "mined_api_sequence", []) or []),
                "cross_task_support": len(set(source_task_ids)),
                "tool_name": name,
                "tool_obj": dataclasses.replace(tool),
                "initial_score": float(getattr(tool, "score", 0.0)),
                "is_shadow_revalidation": (
                    getattr(tool, "lifecycle", "shadow") == "shadow"
                ),
                "time_created": time.strftime("%Y-%m-%d %H:%M:%S"),
            })
        return candidates



    def _semantic_dedup(self, tools: Dict[str, ToolFunction], similarity_threshold: float = 0.85) -> Dict[str, ToolFunction]:
        """
        [FunctionalToolsetManager] Semantically deduplicate tools through embeddings.
        Input tools should already be sorted by descending score.
        Discard a tool when its cosine similarity to an already retained, higher-scoring tool exceeds threshold.

        Args:
            tools: Tool dictionary sorted by descending score.
            similarity_threshold: Similarity threshold, default 0.85.
        Returns:
            Deduplicated tool dictionary.
        """
        if len(tools) <= 1:
            return tools

        # Try embedding-based deduplication, falling back to API-call-set deduplication if embeddings are unavailable.
        if not _HAS_EMBED:
            return self._api_set_dedup(tools)

        try:
            self._ensure_embed_model()
        except Exception:
            return self._api_set_dedup(tools)

        if self.embed_model is None:
            return self._api_set_dedup(tools)

        # Build text from when_to_use + tool name + description + main API calls.
        names = list(tools.keys())
        tool_values = list(tools.values())
        api_calls_by_index = [
            self.analyzer.extract_api_calls(tool.code)
            for tool in tool_values
        ]
        api_sets_by_index = [set(api_calls) for api_calls in api_calls_by_index]
        operation_signatures = [
            getattr(tool, "mined_operation_signature", None) or []
            for tool in tool_values
        ]
        texts = []
        for name, tool, api_calls in zip(
            names,
            tool_values,
            api_calls_by_index,
        ):
            retrieval_text = (getattr(tool, "retrieval_text", None) or "").strip()
            wt = (getattr(tool, "when_to_use", None) or "").strip()
            if retrieval_text:
                text = retrieval_text
            elif wt:
                text = f"Scenario: {wt}\n{name}: {tool.description}. APIs: {', '.join(api_calls)}"
            else:
                text = f"{name}: {tool.description}. APIs: {', '.join(api_calls)}"
            texts.append(text)

        with torch.no_grad():
            embeddings = self.embed_model.encode(
                texts,
                convert_to_tensor=True,
                show_progress_bar=False,
                normalize_embeddings=True
            )

        kept_indices = []
        for i in range(len(names)):
            is_duplicate = False
            current_api_set = api_sets_by_index[i]
            for j in kept_indices:
                kept_api_set = api_sets_by_index[j]
                if not self._api_sets_semantically_comparable(current_api_set, kept_api_set):
                    continue
                current_operation = operation_signatures[i]
                kept_operation = operation_signatures[j]
                if current_operation and kept_operation and current_operation != kept_operation:
                    continue
                sim = torch.sum(embeddings[i] * embeddings[j]).item()
                if sim >= similarity_threshold:
                    is_duplicate = True
                    self.logger.info(
                        f"[Toolset Dedup] Dropping '{names[i]}' (score={tool_values[i].score:.3f}): similar to '{names[j]}' (score={tool_values[j].score:.3f}, sim={sim:.3f})"
                    )
                    break
            if not is_duplicate:
                kept_indices.append(i)

        result = {}
        for idx in kept_indices:
            result[names[idx]] = tool_values[idx]

        self.logger.info(f"[Toolset Dedup] {len(tools)} -> {len(result)} tools (threshold={similarity_threshold})")
        return result

    def _api_set_dedup(self, tools: Dict[str, ToolFunction]) -> Dict[str, ToolFunction]:
        """
        Fallback deduplication by API call sets: retain only the highest-scoring tool for each identical API set.
        Input should already be sorted by descending score.
        """
        seen: list[tuple[frozenset[str], ToolFunction]] = []
        result = {}
        for name, tool in tools.items():
            api_calls = frozenset(self.analyzer.extract_api_calls(tool.code))
            operation_signature = getattr(tool, "mined_operation_signature", None) or []
            duplicate = any(
                api_calls == kept_apis
                and (
                    not operation_signature
                    or not kept_operation
                    or operation_signature == kept_operation
                )
                for kept_apis, kept_operation in seen
            )
            if api_calls and duplicate:
                self.logger.info(
                    f"[Toolset Dedup/API] Dropping '{name}': same API set as existing tool"
                )
                continue
            seen.append((api_calls, operation_signature))
            result[name] = tool
        self.logger.info(f"[Toolset Dedup/API] {len(tools)} -> {len(result)} tools")
        return result

    def _tool_signature(self, tool: ToolFunction) -> Tuple[OperationValue, ...]:
        """Prefer the operation signature; fall back to parameters and API order."""
        operation_signature = getattr(tool, "mined_operation_signature", None) or []
        if operation_signature:
            return tuple(operation_signature)
        params = tuple(sorted(tool.parameters)) if tool.parameters else ()
        api_sequence = tuple(self.analyzer.extract_api_calls(tool.code))
        return (params, api_sequence)



    def get_toolset_code(
        self,
        tools_items: Optional[List[Tuple[str, ToolFunction]]] = None,
    ) -> str:
        """
        [FunctionalToolsetManager] Retrieve complete tool code for prompt injection or initial output.
        tools_items: If None, include all self.tools. Otherwise output code only for the supplied (name, tool) pairs.
        """
        items = (
            tools_items
            if tools_items is not None
            else self._retrieval_tools_items_current_env()[0]
        )
        if not items:
            return ""

        code_lines = [
            "# Retrieved tool implementations for inspection; call by function name when useful.",
            ""
        ]
        for tool_name, tool in items:
            code_lines.append(tool.code)
            code_lines.append("")
        return "\n".join(code_lines)

    def get_used_tool_names_from_trajectory(
        self,
        trajectory: List[Dict],
        candidate_names: Optional[Set[str]] = None,
    ) -> List[str]:
        """
        Parse actually called tool functions from trajectory assistant code.
        Function definitions are not counted as runtime calls.
        """
        tool_names = set(self.tools.keys()) | set(candidate_names or set())
        if not tool_names:
            return []
        used = set()
        for step in trajectory:
            if not isinstance(step, dict):
                continue
            if step.get("role") != "assistant":
                continue
            content = step.get("content") or ""
            code_blocks = self.extractor.extract_code_from_text(content)
            if not code_blocks and "tool_" in content:
                code_blocks = [content]
            for block in code_blocks:
                used.update(self._tool_call_names_from_code(block, tool_names))
        return sorted(used)

    def get_tool_execution_outcomes_from_trajectory(
        self,
        trajectory: List[Dict],
        candidate_names: Optional[Set[str]] = None,
    ) -> Dict[str, List[bool]]:
        """Return per-call-step execution outcomes, separate from task reward."""
        tool_names = set(self.tools.keys()) | set(candidate_names or set())
        outcomes: Dict[str, List[bool]] = defaultdict(list)
        for index, step in enumerate(trajectory or []):
            if not isinstance(step, dict) or step.get("role") != "assistant":
                continue
            content = step.get("content") or ""
            blocks = self.extractor.extract_code_from_text(content)
            if not blocks and "tool_" in content:
                blocks = [content]
            called: Set[str] = set()
            for block in blocks:
                called.update(self._tool_call_names_from_code(block, tool_names))
            if not called:
                continue
            observations: list[str] = []
            for later in trajectory[index + 1:]:
                if not isinstance(later, dict):
                    continue
                if later.get("role") == "assistant":
                    break
                observations.append(str(later.get("content", "") or ""))
            if not observations:
                continue
            succeeded = not observation_has_execution_error(
                "\n".join(observations).lower()
            )
            for name in called:
                outcomes[name].append(succeeded)
        return dict(outcomes)

    def get_defined_tool_names_from_trajectory(
        self,
        trajectory: List[Dict],
        candidate_names: Optional[Set[str]] = None,
    ) -> List[str]:
        """Parse complete Tool function definitions separately from runtime calls."""
        tool_names = set(self.tools.keys()) | set(candidate_names or set())
        defined: Set[str] = set()
        for step in trajectory or []:
            if not isinstance(step, dict) or step.get("role") != "assistant":
                continue
            content = step.get("content") or ""
            blocks = self.extractor.extract_code_from_text(content)
            if not blocks and "def tool_" in content:
                blocks = [content]
            for block in blocks:
                try:
                    tree = ast.parse(block)
                except SyntaxError:
                    continue
                for node in ast.walk(tree):
                    if isinstance(node, ast.FunctionDef) and node.name in tool_names:
                        defined.add(node.name)
        return sorted(defined)




    def record_tool_runtime_from_trajectory(
        self,
        trajectory: List[Dict],
        task_score: float,
        allowed_tool_names: Optional[Set[str]] = None,
    ) -> List[str]:
        """Record actual deployment calls without assigning utility credit."""
        used = self.get_used_tool_names_from_trajectory(trajectory)
        if allowed_tool_names is not None:
            allowed = set(allowed_tool_names)
            used = [name for name in used if name in allowed]
        if not used:
            return []

        safe_score = max(0.0, min(1.0, float(task_score)))
        for name in used:
            tool = self.tools.get(name)
            if tool is None:
                continue
            tool.runtime_use_count = int(
                getattr(tool, "runtime_use_count", 0)
            ) + 1
            if safe_score >= 1.0 - 1e-5:
                tool.runtime_success_count = int(
                    getattr(tool, "runtime_success_count", 0)
                ) + 1
            tool.runtime_success_rate = (
                int(getattr(tool, "runtime_success_count", 0))
                / max(int(getattr(tool, "runtime_use_count", 0)), 1)
            )
            self._touch_tool(tool)

        for index, message in enumerate(trajectory or []):
            if not isinstance(message, dict) or message.get("role") != "assistant":
                continue
            step_tools = self.get_used_tool_names_from_trajectory([message])
            if allowed_tool_names is not None:
                step_tools = [
                    name for name in step_tools if name in allowed_tool_names
                ]
            if not step_tools:
                continue
            observations = []
            for later in trajectory[index + 1:]:
                if not isinstance(later, dict):
                    continue
                if later.get("role") == "assistant":
                    break
                observations.append(str(later.get("content", "") or ""))
            if not observations:
                continue
            failed = observation_has_execution_error(
                "\n".join(observations).lower()
            )
            for name in step_tools:
                tool = self.tools.get(name)
                if tool is None:
                    continue
                tool.runtime_execution_count = int(
                    getattr(tool, "runtime_execution_count", 0)
                ) + 1
                if failed:
                    tool.runtime_execution_failure_count = int(
                        getattr(tool, "runtime_execution_failure_count", 0)
                    ) + 1
                else:
                    tool.runtime_execution_success_count = int(
                        getattr(tool, "runtime_execution_success_count", 0)
                    ) + 1
                self._touch_tool(tool)
        return used

    def record_tool_task_exposure(self, used_tool_names: List[str]) -> int:
        """Count one logical dynamic-test task exposure per unique Tool."""
        updated = 0
        for name in sorted(set(used_tool_names or [])):
            tool = self.tools.get(name)
            if tool is None:
                continue
            tool.task_use_count = int(getattr(tool, "task_use_count", 0)) + 1
            self._touch_tool(tool)
            updated += 1
        return updated

    def update_tool_scores_from_signal(
        self,
        used_tool_names: List[str],
        utility_signal: float,
    ) -> int:
        """Apply one task-relative deployment utility signal per unique Tool."""
        safe_signal = max(-1.0, min(1.0, float(utility_signal)))
        step_size = 1.0 - max(
            0.0,
            min(1.0, float(self.utility_momentum)),
        )
        updated = 0
        for name in sorted(set(used_tool_names or [])):
            tool = self.tools.get(name)
            if tool is None:
                continue
            tool.score = max(
                -1.0,
                min(1.0, float(tool.score) + step_size * safe_signal),
            )
            self._touch_tool(tool)
            updated += 1
        return updated



    def prune_tools(self):
        """
        [FunctionalToolsetManager] Prune low-utility tools employed enough times, aligned with experience_manager.
        Removal condition: score < prune_threshold and task_use_count > min_usage_for_prune.
        """
        num_before = len(self.tools)
        if num_before == 0:
            return
        to_remove = []
        remove_reasons = {}
        for name, tool in self.tools.items():
            low_score = (
                tool.score < self.prune_threshold
                and getattr(tool, "task_use_count", 0) > self.min_usage_for_prune
            )
            low_runtime_success = (
                getattr(tool, "runtime_use_count", 0) >= self.min_runtime_uses_for_gate
                and getattr(tool, "runtime_success_rate", 0.0) < self.min_runtime_success_rate
            )
            if low_runtime_success:
                tool.lifecycle = "shadow"
                tool.lifecycle_reason = "runtime_success_gate_failed"
                self._touch_tool(tool)
                self.logger.info(
                    f"[Toolset] Demoted {name} to shadow: runtime_success_rate={getattr(tool, 'runtime_success_rate', 0.0):.3f}, uses={getattr(tool, 'runtime_use_count', 0):d}",
                )
                continue
            elif low_score:
                tool.lifecycle = "disabled"
                tool.lifecycle_reason = "utility_prune_threshold_failed"
                self._touch_tool(tool)
                remove_reasons[name] = (
                    f"score={tool.score:.3f} < {self.prune_threshold:.3f}, "
                    f"task_use_count={getattr(tool, 'task_use_count', 0)}"
                )
        num_pruned = len(to_remove)
        for name in to_remove:
            del self.tools[name]
        num_after = len(self.tools)
        self.logger.info(
            f"[Toolset] Prune: before={num_before:d} tools | after eval prune: removed={num_pruned:d} tools {(f'(reasons: {remove_reasons})' if to_remove else '')} | remaining={num_after:d} tools",
        )

    def _toolset_env_payload(self) -> ToolRecord:
        """Current runtime environment tag, recorded in each tool and at the top level of toolset.json."""
        e = self._full_config.get("env") or {}
        out: ToolRecord = {"type": str(e.get("type", "unknown"))}
        wid = e.get("workspace_id")
        if wid is not None and str(wid).strip():
            out["workspace_id"] = str(wid).strip()
        return out

    @staticmethod
    def _normalize_env_tag(env: ToolPayload) -> Optional[ToolRecord]:
        if env is None:
            return None
        if isinstance(env, str) and env.strip():
            return {"type": env.strip()}
        if isinstance(env, dict):
            out: ToolRecord = {}
            if env.get("type") is not None:
                out["type"] = str(env["type"])
            wid = env.get("workspace_id")
            if wid is not None and str(wid).strip():
                out["workspace_id"] = str(wid).strip()
            return out if out.get("type") else None
        return None

    def _toolset_file_env_matches_runtime(
        self,
        stored: ToolPayload,
    ) -> Tuple[bool, str]:
        """Check whether the file-level env matches the current runtime. Missing env denotes legacy data."""
        cur = self._toolset_env_payload()
        ns = self._normalize_env_tag(stored)
        if ns is None:
            return True, "legacy_missing_root_env"
        if ns.get("type") != cur.get("type"):
            return False, f"root type mismatch (file={ns.get('type')!r} runtime={cur.get('type')!r})"
        if ns.get("workspace_id") != cur.get("workspace_id"):
            return (
                False,
                f"root workspace_id mismatch (file={ns.get('workspace_id')!r} runtime={cur.get('workspace_id')!r})",
            )
        return True, "ok"

    def _tool_env_matches_runtime(self, tool_env: ToolPayload) -> bool:
        """Check whether a tool env matches the current runtime, for retrieval/injection filtering."""
        cur = self._toolset_env_payload()
        nt = self._normalize_env_tag(tool_env)
        if nt is None:
            return False
        if nt.get("type") != cur.get("type"):
            return False
        return nt.get("workspace_id") == cur.get("workspace_id")

    def _tools_items_current_env(
        self,
        *,
        include_non_active: bool = False,
    ) -> List[Tuple[str, ToolFunction]]:
        return [
            (n, t)
            for n, t in self.tools.items()
            if self._tool_env_matches_runtime(getattr(t, "env", None))
            and (
                include_non_active
                or getattr(t, "lifecycle", "shadow") == "active"
            )
        ]

    def _retrieval_tools_items_current_env(
        self,
    ) -> Tuple[List[Tuple[str, ToolFunction]], str]:
        """Choose the deployment pool without changing lifecycle state."""
        current_env_tools = self._tools_items_current_env(include_non_active=True)
        active = [
            (name, tool)
            for name, tool in current_env_tools
            if getattr(tool, "lifecycle", "shadow") == "active"
        ]
        shadow = [
            (name, tool)
            for name, tool in current_env_tools
            if getattr(tool, "lifecycle", "shadow") == "shadow"
        ]
        disabled_count = sum(
            getattr(tool, "lifecycle", "shadow") == "disabled"
            for _name, tool in current_env_tools
        )
        if active:
            selected = active
            mode = "active"
        elif self.shadow_fallback_when_no_active and shadow:
            selected = shadow
            mode = "shadow_fallback"
        else:
            selected = []
            mode = "empty"
        self.last_retrieval_pool_info = {
            "tool_pool_mode": mode,
            "active_tool_count": len(active),
            "shadow_tool_count": len(shadow),
            "disabled_tool_count": disabled_count,
        }
        return selected, mode


    def save_toolset(self, filepath: Optional[str] = None):
        """
        [FunctionalToolsetManager] Save the current toolset to disk.

        Args:
            filepath: Destination path, defaulting to toolset_dir/toolset.json when None.
        """
        if filepath is None:
            filepath = self.toolset_dir / "toolset.json"
        else:
            filepath = Path(filepath)

        save_key = str(filepath.resolve())
        if (
            self.last_saved_revision == self.dirty_revision
            and self._last_saved_path == save_key
        ):
            return False

        filepath.parent.mkdir(parents=True, exist_ok=True)

        env_pl = self._toolset_env_payload()
        toolset_data = {
            "schema_version": 3,
            "env": dict(env_pl),
            "tools": {
                name: {
                    "name": tool.name,
                    "code": tool.code,
                    "description": tool.description,
                    "when_to_use": getattr(tool, "when_to_use", "") or "",
                    "env": dict(getattr(tool, "env", None) or env_pl),
                    "parameters": tool.parameters,
                    "usage_count": tool.usage_count,
                    "success_rate": tool.success_rate,
                    "score": getattr(tool, "score", 0.0),
                    "task_use_count": getattr(tool, "task_use_count", 0),
                    "runtime_use_count": getattr(tool, "runtime_use_count", 0),
                    "runtime_success_count": getattr(tool, "runtime_success_count", 0),
                    "runtime_success_rate": getattr(tool, "runtime_success_rate", 0.0),
                    "runtime_execution_count": getattr(tool, "runtime_execution_count", 0),
                    "runtime_execution_success_count": getattr(tool, "runtime_execution_success_count", 0),
                    "runtime_execution_failure_count": getattr(tool, "runtime_execution_failure_count", 0),
                    "source_task_ids": list(getattr(tool, "source_task_ids", []) or []),
                    "mined_api_sequence": list(getattr(tool, "mined_api_sequence", []) or []),
                    "lifecycle": getattr(tool, "lifecycle", "shadow"),
                    "lifecycle_reason": getattr(tool, "lifecycle_reason", ""),
                    "tool_type": getattr(tool, "tool_type", "analytical"),
                    "apps": list(getattr(tool, "apps", []) or []),
                    "reference_apis": list(getattr(tool, "reference_apis", []) or []),
                    "auth_apis": list(getattr(tool, "auth_apis", []) or []),
                    "read_apis": list(getattr(tool, "read_apis", []) or []),
                    "action_apis": list(getattr(tool, "action_apis", []) or []),
                    "validation_level": getattr(tool, "validation_level", "unvalidated"),
                    "shadow_exposure_count": getattr(tool, "shadow_exposure_count", 0),
                    "definition_count": getattr(tool, "definition_count", 0),
                    "call_count": getattr(tool, "call_count", 0),
                    "execution_success_count": getattr(tool, "execution_success_count", 0),
                    "execution_failure_count": getattr(tool, "execution_failure_count", 0),
                    "validation_task_ids": list(getattr(tool, "validation_task_ids", []) or []),
                    "static_ab_count": getattr(tool, "static_ab_count", 0),
                    "static_ab_gain_sum": getattr(tool, "static_ab_gain_sum", 0.0),
                    "mined_operation_signature": list(getattr(tool, "mined_operation_signature", []) or []),
                    "retrieval_profile": dict(getattr(tool, "retrieval_profile", {}) or {}),
                    "retrieval_text": getattr(tool, "retrieval_text", "") or "",
                    "source_query_coverage": dict(getattr(tool, "source_query_coverage", {}) or {}),
                    "created_at_evolve_iteration": getattr(
                        tool,
                        "created_at_evolve_iteration",
                        None,
                    ),
                    "created_at": getattr(tool, "created_at", "") or "",
                    "updated_at": getattr(tool, "updated_at", "") or "",
                }
                for name, tool in self.tools.items()
            },
            "runtime_state": {
                "previous_test_task_scores": {
                    str(task_id): float(score)
                    for task_id, score in self.previous_test_task_scores.items()
                },
            },
            "config": {
                "min_success_rate": self.min_success_rate,
                "max_tools": self.max_tools,
                "min_inject_score": self.min_inject_score,
                "low_value_wrapper_min_inject_score": self.low_value_wrapper_min_inject_score,
                "min_runtime_success_rate": self.min_runtime_success_rate,
                "min_runtime_uses_for_gate": self.min_runtime_uses_for_gate,
                "utility_update_mode": self.utility_update_mode,
            },
        }

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(toolset_data, f, indent=2, ensure_ascii=False)

        self.logger.info(f"Saved toolset to {filepath}")
        self.last_saved_revision = self.dirty_revision
        self._last_saved_path = save_key
        return True

    def load_toolset(self, filepath: Optional[str] = None):
        """
        [FunctionalToolsetManager] Load a toolset from disk.

        Args:
            filepath: Source path, defaulting to toolset_dir/toolset.json when None.
        """
        if filepath is None:
            filepath = self.toolset_dir / "toolset.json"
        else:
            filepath = Path(filepath)

        if not filepath.exists():
            self.logger.warning(f"Toolset file not found: {filepath}")
            return

        with open(filepath, 'r', encoding='utf-8') as f:
            toolset_data = json.load(f)

        stored_root = toolset_data.get("env")
        ok_root, root_reason = self._toolset_file_env_matches_runtime(stored_root)
        if not ok_root:
            self.logger.error(
                f'[Toolset] Refusing to load {filepath}: file env incompatible ({root_reason}). file={stored_root} runtime={self._toolset_env_payload()}',
            )
            return
        if root_reason == "legacy_missing_root_env":
            self.logger.warning(
                f'[Toolset] {filepath} has no top-level env; loading tools stamped with current runtime {self._toolset_env_payload()}',
            )

        stamp_env = self._normalize_env_tag(stored_root) or self._toolset_env_payload()
        runtime_state = toolset_data.get("runtime_state") or {}
        self.previous_test_task_scores = {
            str(task_id): float(score)
            for task_id, score in (
                runtime_state.get("previous_test_task_scores") or {}
            ).items()
        }
        migration_timestamp = datetime.fromtimestamp(
            filepath.stat().st_mtime,
            tz=timezone.utc,
        ).isoformat(timespec="microseconds")

        valid_keys = {f.name for f in dataclasses.fields(ToolFunction)}
        self.tools = {}
        for name, tool_data in toolset_data.get("tools", {}).items():
            d = {k: v for k, v in dict(tool_data).items() if k in valid_keys}
            d.setdefault("score", 0.0)
            d.setdefault("task_use_count", 0)
            d.setdefault("runtime_use_count", 0)
            d.setdefault("runtime_success_count", 0)
            d.setdefault("runtime_success_rate", 0.0)
            d.setdefault("runtime_execution_count", 0)
            d.setdefault("runtime_execution_success_count", 0)
            d.setdefault("runtime_execution_failure_count", 0)
            d.setdefault("when_to_use", "")
            d.setdefault("source_task_ids", [])
            d.setdefault("mined_api_sequence", [])
            d.setdefault("lifecycle", "shadow")
            d.setdefault("lifecycle_reason", "migrated_legacy_tool")
            migrated_apis = self.analyzer.extract_api_calls(d.get("code", "") or "")
            migrated_roles = [classify_api(api) for api in migrated_apis]
            d.setdefault(
                "tool_type",
                "action"
                if "action" in migrated_roles
                else "auth"
                if migrated_roles and all(role == "auth" for role in migrated_roles)
                else "reference"
                if migrated_roles and all(role == "reference" for role in migrated_roles)
                else "analytical",
            )
            d.setdefault(
                "apps",
                sorted({
                    api.split(".")[1]
                    for api in migrated_apis
                    if api.startswith("apis.") and len(api.split(".")) > 2
                    and api.split(".")[1] not in {"api_docs", "supervisor"}
                }),
            )
            d.setdefault(
                "reference_apis",
                [api for api in migrated_apis if classify_api(api) == "reference"],
            )
            d.setdefault(
                "auth_apis",
                [api for api in migrated_apis if classify_api(api) == "auth"],
            )
            d.setdefault(
                "read_apis",
                [api for api in migrated_apis if classify_api(api) == "read"],
            )
            d.setdefault(
                "action_apis",
                [api for api in migrated_apis if classify_api(api) == "action"],
            )
            d.setdefault("validation_level", "unvalidated")
            d.setdefault("shadow_exposure_count", 0)
            d.setdefault("definition_count", 0)
            d.setdefault("call_count", 0)
            d.setdefault("execution_success_count", 0)
            d.setdefault("execution_failure_count", 0)
            d.setdefault("validation_task_ids", [])
            d.setdefault("static_ab_count", 0)
            d.setdefault("static_ab_gain_sum", 0.0)
            d.setdefault("mined_operation_signature", [])
            d.setdefault("retrieval_profile", {})
            d.setdefault("retrieval_text", "")
            d.setdefault("source_query_coverage", {})
            if not d.get("created_at"):
                d["created_at"] = migration_timestamp
            if not d.get("updated_at"):
                d["updated_at"] = d["created_at"]
            per = self._normalize_env_tag(d.get("env"))
            if per == stamp_env:
                d["env"] = dict(stamp_env)
            else:
                if per:
                    self.logger.warning(
                        f'[Toolset] tool {name!r} env {per} inconsistent with file env {stamp_env}; using file env',
                    )
                d["env"] = dict(stamp_env)
            loaded_tool = ToolFunction(**d)
            self._synchronize_tool_api_roles(loaded_tool)
            self.tools[name] = loaded_tool
        self.tool_embeddings = None
        self._tool_order = []
        self._mark_selection_dirty()

        self.logger.info(f"Loaded {len(self.tools)} tools from {filepath}")
