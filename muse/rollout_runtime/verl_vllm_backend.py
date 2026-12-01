"""Inference backend for Engine-runtime-owned asynchronous vLLM servers."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Protocol, TypeAlias, Union
from http.client import RemoteDisconnected
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from muse.rollout_runtime.inference_failures import InferenceTransportError

from muse.rollout_runtime.contracts import InferenceKind
from muse.rollout_runtime.choice_logprobs import add_choice_logprob
from muse.rollout_runtime.inference import InferenceRequest, InferenceResult
from muse.rollout_runtime.prompt_builder import normalize_token_ids
from muse.rollout_runtime.generation_details import generation_details
from muse.type_contracts import (
    InferenceOptionValue,
    JsonObject,
    PromptRef,
    SamplingParamsRef,
    TokenizerRef,
)


ChoiceTokenId: TypeAlias = Union[int, str]
ChoiceTokenLabels: TypeAlias = Mapping[ChoiceTokenId, str]
ChoiceLogprobTransport: TypeAlias = Callable[
    [str, JsonObject],
    Awaitable[JsonObject],
]
DecodedOutput: TypeAlias = Union[str, JsonObject]


class VerlServerClient(Protocol):
    async def _acquire_server(self, request_id: str): ...
    def _release_server(self, server_id: object) -> None: ...


class VerlChoiceLogprobError(RuntimeError):
    pass


class VerlChoiceLogprobHTTPClient:
    """Use the same verl-owned vLLM server's completion API for top logprobs."""

    def __init__(
        self,
        *,
        addresses: Sequence[str],
        model: str,
        tokenizer: TokenizerRef,
        transport: ChoiceLogprobTransport | None = None,
        timeout_seconds: float = 60.0,
    ) -> None:
        if not addresses:
            raise ValueError("at least one verl vLLM server address is required")
        self._addresses = list(addresses)
        self._model = str(model)
        self._tokenizer = tokenizer
        self._transport = transport or self._post_json
        self._timeout_seconds = float(timeout_seconds)
        self._next_address = 0

    async def score(
        self,
        *,
        prompt_ids: list[int],
        sampling_params: Mapping[str, InferenceOptionValue],
        choice_token_labels: ChoiceTokenLabels,
    ) -> dict[str, float]:
        address = self._addresses[self._next_address % len(self._addresses)]
        self._next_address += 1
        url = f"http://{address}/v1/completions"
        allowed_token_ids = [int(token_id) for token_id in choice_token_labels]
        payload = {
            "model": self._model,
            "prompt": prompt_ids,
            "max_tokens": 1,
            "temperature": 0.0,
            "logprobs": max(len(allowed_token_ids), 1),
            "allowed_token_ids": allowed_token_ids,
        }
        response = await self._transport(url, payload)
        try:
            top_logprobs = response["choices"][0]["logprobs"]["top_logprobs"][0]
        except (KeyError, IndexError, TypeError) as exc:
            raise VerlChoiceLogprobError(
                "verl vLLM completion response omitted top_logprobs"
            ) from exc

        decoded_to_label: dict[str, str] = {}
        for token_id, label in choice_token_labels.items():
            decoded = self._tokenizer.decode(
                [int(token_id)],
                skip_special_tokens=False,
            )
            decoded_to_label[str(decoded)] = str(label)
            decoded_to_label[str(decoded).strip()] = str(label)

        scores: dict[str, float] = {}
        for decoded_token, score in top_logprobs.items():
            label = decoded_to_label.get(str(decoded_token))
            if label is None:
                label = decoded_to_label.get(str(decoded_token).strip())
            if label is not None:
                add_choice_logprob(scores, label, score)
        expected_labels = {str(label) for label in choice_token_labels.values()}
        if set(scores) != expected_labels:
            raise VerlChoiceLogprobError(
                f"missing choice logprobs: {sorted(expected_labels - set(scores))}"
            )
        return scores

    async def score_batch(
        self,
        *,
        prompt_ids_batch: Sequence[list[int]],
        sampling_params: Mapping[str, InferenceOptionValue],
        choice_token_labels_batch: Sequence[ChoiceTokenLabels],
    ) -> list[dict[str, float]]:
        if len(prompt_ids_batch) != len(choice_token_labels_batch):
            raise ValueError("choice-token labels must match prompt batch length")
        if not prompt_ids_batch:
            return []
        allowed_token_ids = [int(token_id) for token_id in choice_token_labels_batch[0]]
        allowed_set = set(allowed_token_ids)
        if any({int(token_id) for token_id in labels} != allowed_set for labels in choice_token_labels_batch):
            raise ValueError("all prompts in a choice-logprob batch must share choices")

        address = self._addresses[self._next_address % len(self._addresses)]
        self._next_address += 1
        payload = {
            "model": self._model,
            "prompt": [list(prompt_ids) for prompt_ids in prompt_ids_batch],
            "max_tokens": 1,
            "temperature": 0.0,
            "logprobs": max(len(allowed_token_ids), 1),
            "allowed_token_ids": allowed_token_ids,
        }
        response = await self._transport(f"http://{address}/v1/completions", payload)
        choices = response.get("choices")
        if not isinstance(choices, list) or len(choices) != len(prompt_ids_batch):
            raise VerlChoiceLogprobError(
                "verl vLLM completion response cardinality did not match prompt batch"
            )

        ordered: list[dict[str, float] | None] = [None] * len(prompt_ids_batch)
        for fallback_index, choice in enumerate(choices):
            try:
                index = int(choice.get("index", fallback_index))
                top_logprobs = choice["logprobs"]["top_logprobs"][0]
                labels = choice_token_labels_batch[index]
            except (KeyError, IndexError, TypeError, ValueError) as exc:
                raise VerlChoiceLogprobError(
                    "verl vLLM batch completion response omitted top_logprobs or index"
                ) from exc
            decoded_to_label = {}
            for token_id, label in labels.items():
                decoded = str(self._tokenizer.decode([int(token_id)], skip_special_tokens=False))
                decoded_to_label[decoded] = str(label)
                decoded_to_label[decoded.strip()] = str(label)
            scores = {}
            for token, score in top_logprobs.items():
                label = decoded_to_label.get(str(token))
                if label is None:
                    label = decoded_to_label.get(str(token).strip())
                if label is not None:
                    add_choice_logprob(scores, label, score)
            expected = {str(label) for label in labels.values()}
            if set(scores) != expected or not 0 <= index < len(ordered):
                raise VerlChoiceLogprobError("missing or invalid batched choice logprobs")
            ordered[index] = scores
        if any(scores is None for scores in ordered):
            raise VerlChoiceLogprobError("duplicate or missing batch response index")
        return [scores for scores in ordered if scores is not None]


    async def _post_json(self, url: str, payload: JsonObject) -> JsonObject:
        def send() -> JsonObject:
            request = Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            started = time.monotonic()
            try:
                with urlopen(request, timeout=self._timeout_seconds) as response:
                    return json.loads(response.read().decode("utf-8"))
            except Exception as error:
                prompts = payload.get("prompt", [])
                lengths = ([len(p) for p in prompts] if prompts and isinstance(prompts[0], list)
                           else [len(prompts)])
                # Only a refused/broken model-server connection indicates a dead
                # backend. HTTP status failures and ordinary timeouts remain local
                # scoring errors; an arbitrary URLError is not restart evidence.
                reason = error.reason if isinstance(error, URLError) else error
                failure_type = (
                    InferenceTransportError
                    if not isinstance(error, HTTPError) and isinstance(reason, (
                        ConnectionRefusedError, ConnectionResetError,
                        BrokenPipeError, RemoteDisconnected,
                    ))
                    else VerlChoiceLogprobError
                )
                raise failure_type(
                    f"Choice HTTP request failed: url={url}, request_id={payload.get('request_id')}, "
                    f"prompt_lengths={lengths}, timeout={self._timeout_seconds}s, "
                    f"elapsed={time.monotonic() - started:.2f}s, "
                    f"cause={type(error).__name__}: {error}"
                ) from error

        return await asyncio.to_thread(send)


class VerlVLLMBackend:
    """Submit individual requests to verl without owning the server lifecycle.

    The official ``LLMServerClient`` deliberately creates a private request id
    for each turn.  MUSE needs its public request id to remain abortable, so this
    adapter uses the client's load balancer but calls the selected server with
    the original id.
    """

    def __init__(
        self,
        client: VerlServerClient,
        tokenizer: TokenizerRef,
        *,
        choice_logprob_client: VerlChoiceLogprobHTTPClient | None = None,
    ) -> None:
        self._client = client
        self._tokenizer = tokenizer
        self._choice_logprob_client = choice_logprob_client

    def supports_native_batch(
        self,
        requests: Sequence[InferenceRequest],
    ) -> bool:
        return bool(requests) and self._choice_logprob_client is not None and all(
            request.kind is InferenceKind.LOGPROB
            and request.metadata.get("choice_token_labels")
            for request in requests
        )

    async def generate_batch(
        self,
        requests: Sequence[InferenceRequest],
    ) -> list[InferenceResult]:
        if not requests:
            return []
        if not self.supports_native_batch(requests):
            return await asyncio.gather(*(self.generate(request) for request in requests))

        first_params = self._sampling_params_to_dict(requests[0].sampling_params)
        scores_batch = await self._choice_logprob_client.score_batch(
            prompt_ids_batch=[
                self._normalize_prompt(request.prompt) for request in requests
            ],
            sampling_params=first_params,
            choice_token_labels_batch=[
                request.metadata["choice_token_labels"] for request in requests
            ],
        )
        if len(scores_batch) != len(requests):
            raise VerlChoiceLogprobError(
                "choice-logprob result cardinality did not match request batch"
            )
        return [
            InferenceResult(
                request_id=request.request_id,
                output=scores,
                raw_output=scores,
            )
            for request, scores in zip(requests, scores_batch)
        ]

    async def generate(self, request: InferenceRequest) -> InferenceResult:
        prompt_ids = self._normalize_prompt(request.prompt)
        sampling_params = self._sampling_params_to_dict(request.sampling_params)
        choice_token_labels = request.metadata.get("choice_token_labels")
        if (
            request.kind is InferenceKind.LOGPROB
            and choice_token_labels
            and self._choice_logprob_client is not None
        ):
            scores = await self._choice_logprob_client.score(
                prompt_ids=prompt_ids,
                sampling_params=sampling_params,
                choice_token_labels=choice_token_labels,
            )
            return InferenceResult(
                request_id=request.request_id,
                output=scores,
                raw_output=scores,
            )
        server_id, server = await self._client._acquire_server(request.request_id)
        try:
            raw_output = await server.generate.remote(
                request_id=request.request_id,
                prompt_ids=prompt_ids,
                sampling_params=sampling_params,
                priority=int(request.metadata.get("priority", 0)),
            )
        finally:
            self._client._release_server(server_id)

        token_ids = list(getattr(raw_output, "token_ids", None) or [])
        output: DecodedOutput = self._tokenizer.decode(
            token_ids,
            skip_special_tokens=True,
        )
        if request.kind is InferenceKind.LOGPROB and choice_token_labels:
            output = {}
            log_probs = list(getattr(raw_output, "log_probs", None) or [])
            if token_ids and log_probs:
                label = choice_token_labels.get(token_ids[0])
                if label is None:
                    label = choice_token_labels.get(str(token_ids[0]))
                if label is not None:
                    output[str(label)] = float(log_probs[0])
        elif request.metadata.get("return_generation_details"):
            output = generation_details(output, raw_output)

        return InferenceResult(
            request_id=request.request_id,
            output=output,
            raw_output=raw_output,
        )

    async def abort(self, request_id: str) -> None:
        server_id, server = await self._client._acquire_server(request_id)
        try:
            await server.abort_request.remote(request_id=request_id)
        finally:
            self._client._release_server(server_id)

    async def shutdown(self) -> None:
        """The trainer owns the Ray server; Broker shutdown must not kill it."""

    def _normalize_prompt(self, prompt: PromptRef) -> list[int]:
        if isinstance(prompt, str):
            return list(
                normalize_token_ids(
                    self._tokenizer.encode(prompt, add_special_tokens=False)
                )
            )
        if isinstance(prompt, Mapping):
            return list(normalize_token_ids(prompt))
        if isinstance(prompt, Sequence) and not isinstance(
            prompt,
            (str, bytes, bytearray),
        ):
            return list(normalize_token_ids(prompt))
        raise TypeError("verl vLLM prompt must be text, a token mapping, or token IDs")

    @staticmethod
    def _sampling_params_to_dict(
        params: SamplingParamsRef,
    ) -> dict[str, InferenceOptionValue]:
        if isinstance(params, Mapping):
            return dict(params)
        fields = getattr(params, "__struct_fields__", None)
        if fields:
            return {field: getattr(params, field) for field in fields}
        try:
            return dict(vars(params))
        except TypeError as exc:
            raise TypeError(
                "sampling params must be a mapping or expose serializable fields"
            ) from exc
