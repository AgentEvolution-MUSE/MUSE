"""Bounded CPU prompt construction for the asynchronous rollout runtime."""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Union

from muse.type_contracts import MUSEAgentRef, TokenizerRef


PromptCallableResult = Union[Any, "PromptBuildResult", tuple[int, ...], str]
PromptCallable = Callable[..., PromptCallableResult]
PromptArgument = Union[Any, "PromptSnapshot", MUSEAgentRef, TokenizerRef, str, int, bool]


def normalize_token_ids(tokenized: Any) -> tuple[int, ...]:
    """Normalize tokenizer/vLLM token containers to one flat token sequence."""
    if isinstance(tokenized, Mapping):
        for key in ("prompt_token_ids", "input_ids"):
            if key in tokenized:
                tokenized = tokenized[key]
                break
        else:
            raise TypeError(
                "token mapping does not contain prompt_token_ids or input_ids"
            )

    tolist = getattr(tokenized, "tolist", None)
    if callable(tolist):
        tokenized = tolist()
    if isinstance(tokenized, (str, bytes)) or not isinstance(
        tokenized, Sequence
    ):
        raise TypeError(
            "tokenizer output must be token IDs or a token mapping"
        )

    values = list(tokenized)
    if values:
        nested = values[0]
        nested_tolist = getattr(nested, "tolist", None)
        if callable(nested_tolist):
            nested = nested_tolist()
        if isinstance(nested, Sequence) and not isinstance(
            nested, (str, bytes)
        ):
            if len(values) != 1:
                raise ValueError(
                    "expected exactly one tokenized prompt"
                )
            values = list(nested)
    return tuple(int(token_id) for token_id in values)


@dataclass(frozen=True)
class PromptSnapshot:
    uid: str
    revision: int
    messages: tuple[tuple[str, str], ...]
    rag_message: str
    is_eval: bool


@dataclass(frozen=True)
class PromptBuildResult:
    prompt_token_ids: tuple[int, ...]
    revision: int
    prompt_hash: str


def snapshot_agent_prompt(
    agent: MUSEAgentRef,
    *,
    uid: str,
    is_eval: bool,
    revision: int,
) -> PromptSnapshot:
    """Capture the mutable CMT state before CPU work is dispatched."""
    cmt = agent._get_or_create_cmt(uid)
    raw_messages = cmt.prepare_next_llm_context()
    messages: list[tuple[str, str]] = []
    for message in raw_messages:
        if isinstance(message, dict):
            role = message.get("role", "")
            content = message.get("content", "")
        else:
            role = getattr(message, "role", "")
            content = getattr(message, "content", "")
        messages.append((str(role), str(content)))
    dynamic_allocation = bool(
        getattr(agent, "config", {})
        .get("context_manager", {})
        .get("dynamic_allocation", True)
    )
    rag_message = (
        str(getattr(cmt, "dynamic_symbolic_integration", "") or "")
        if dynamic_allocation
        else ""
    )
    return PromptSnapshot(
        uid=uid,
        revision=revision,
        messages=tuple(messages),
        rag_message=rag_message,
        is_eval=is_eval,
    )


class PromptBuildExecutor:
    """Run rendering and tokenization outside the Coordinator event loop."""

    def __init__(self, *, max_workers: int = 4, max_pending: int = 64) -> None:
        if max_workers <= 0:
            raise ValueError("max_workers must be greater than zero")
        if max_pending <= 0:
            raise ValueError("max_pending must be greater than zero")
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="muse-prompt",
        )
        self._pending = asyncio.Semaphore(max_pending)
        self._serialized = asyncio.Lock()
        self._closed = False

    async def build(
        self,
        snapshot: PromptSnapshot,
        tokenizer: TokenizerRef,
    ) -> PromptBuildResult:
        return await self._submit(self._build_snapshot, snapshot, tokenizer)

    async def run(
        self,
        function: PromptCallable,
        *args: PromptArgument,
        **kwargs: PromptArgument,
    ) -> PromptCallableResult:
        if kwargs:
            from functools import partial

            function = partial(function, **kwargs)
        return await self._submit(function, *args)

    async def run_serialized(
        self,
        function: PromptCallable,
        *args: PromptArgument,
        **kwargs: PromptArgument,
    ) -> PromptCallableResult:
        """Offload mutable model/context work while serializing GPU access."""
        async with self._serialized:
            return await self.run(function, *args, **kwargs)

    async def build_legacy(
        self,
        agent: MUSEAgentRef,
        *,
        uid: str,
        is_eval: bool,
        revision: int,
    ) -> PromptBuildResult:
        return await self._submit(
            self._build_legacy,
            agent,
            uid,
            is_eval,
            revision,
        )

    async def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        await asyncio.to_thread(
            self._executor.shutdown,
            wait=True,
            cancel_futures=True,
        )

    async def _submit(
        self,
        function: PromptCallable,
        *args: PromptArgument,
    ) -> PromptCallableResult:
        if self._closed:
            raise RuntimeError("prompt builder is shut down")
        async with self._pending:
            if self._closed:
                raise RuntimeError("prompt builder is shut down")
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(self._executor, function, *args)

    @staticmethod
    def _build_snapshot(
        snapshot: PromptSnapshot,
        tokenizer: TokenizerRef,
    ) -> PromptBuildResult:
        messages = [
            {"role": role, "content": content}
            for role, content in snapshot.messages
        ]
        if snapshot.rag_message:
            messages.insert(
                min(1, len(messages)),
                {
                    "role": "system",
                    "content": (
                        "[Retrieved Symbolic Entries for this Task]:\n"
                        f"{snapshot.rag_message}"
                    ),
                },
            )

        system_contents: list[str] = []
        non_system_messages: list[dict[str, str]] = []
        seen_system: set[str] = set()
        for message in messages:
            role = str(message.get("role", "")).lower()
            content = str(message.get("content", "")).strip()
            if not content:
                continue
            if role == "system":
                if content not in seen_system:
                    seen_system.add(content)
                    system_contents.append(content)
            else:
                non_system_messages.append(message)
        prepared: list[dict[str, str]] = []
        if system_contents:
            prepared.append(
                {
                    "role": "system",
                    "content": "\n\n---\n\n".join(system_contents),
                }
            )
        prepared.extend(non_system_messages)
        token_ids = normalize_token_ids(
            tokenizer.apply_chat_template(
                prepared,
                tokenize=True,
                add_generation_prompt=True,
            )
        )
        return PromptBuildExecutor._result(token_ids, snapshot.revision)

    @staticmethod
    def _normalize_token_ids(tokenized: Any) -> tuple[int, ...]:
        return normalize_token_ids(tokenized)

    @staticmethod
    def _build_legacy(
        agent: MUSEAgentRef,
        uid: str,
        is_eval: bool,
        revision: int,
    ) -> PromptBuildResult:
        prompts = agent.prepare_step([uid], is_eval=is_eval)
        if not prompts or not prompts[0]:
            raise RuntimeError(f"agent produced no prompt for {uid}")
        encode = getattr(getattr(agent, "tokenizer", None), "encode", None)
        if not callable(encode):
            raise RuntimeError("agent tokenizer does not provide encode")
        token_ids = normalize_token_ids(encode(prompts[0]))
        return PromptBuildExecutor._result(token_ids, revision)

    @staticmethod
    def _result(token_ids: tuple[int, ...], revision: int) -> PromptBuildResult:
        digest = hashlib.sha256(
            ",".join(str(token_id) for token_id in token_ids).encode("ascii")
        ).hexdigest()
        return PromptBuildResult(
            prompt_token_ids=token_ids,
            revision=revision,
            prompt_hash=digest,
        )
