"""Search-R1/SIOP-compatible local retrieval client."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable, Iterable, List, Optional
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class RetrievalError(RuntimeError):
    """Infrastructure failure while calling or decoding the retriever."""


@dataclass(frozen=True)
class Passage:
    title: str
    text: str
    score: Optional[float] = None


class RetrievalClient:
    def __init__(
        self,
        url: str,
        topk: int = 3,
        timeout: float = 10.0,
        transport: Optional[Callable] = None,
    ):
        self.url = url
        self.topk = int(topk)
        self.timeout = float(timeout)
        self._transport = transport or urlopen

    def search(self, queries: Iterable[str]) -> List[List[Passage]]:
        query_list = list(queries)
        payload = {
            "queries": query_list,
            "topk": self.topk,
            "return_scores": True,
        }
        request = Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        try:
            with self._transport(request, timeout=self.timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except (HTTPError, URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            raise RetrievalError(f"Retriever request failed: {exc}") from exc
        if not isinstance(data, dict) or not isinstance(data.get("result"), list):
            raise RetrievalError("Retriever response must contain a list-valued 'result'.")
        raw_groups = data["result"]
        if len(raw_groups) != len(query_list):
            raise RetrievalError("Retriever returned a different number of result groups than queries.")
        return [self._normalize_group(group) for group in raw_groups]

    @staticmethod
    def _normalize_group(group) -> List[Passage]:
        if not isinstance(group, list):
            raise RetrievalError("Each retriever result group must be a list.")
        passages = []
        for item in group:
            if not isinstance(item, dict):
                raise RetrievalError("Retriever documents must be objects.")
            document = item.get("document", item)
            if not isinstance(document, dict):
                raise RetrievalError("Retriever document payload must be an object.")
            title = str(document.get("title", "")).strip()
            text = str(document.get("text", document.get("snippet", ""))).strip()
            contents = str(document.get("contents", ""))
            if contents and not text:
                parts = contents.split("\n", 1)
                title = title or parts[0].strip()
                text = parts[1].strip() if len(parts) > 1 else ""
            score = item.get("score", document.get("score"))
            passages.append(Passage(title, text, float(score) if score is not None else None))
        return passages
