"""Local E5 + FAISS retriever with the Search-R1/SIOP HTTP contract."""

from __future__ import annotations

import argparse
import asyncio
from collections import OrderedDict
from contextlib import suppress
from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Any, Dict, List, Protocol, Sequence


class RetrieverBackend(Protocol):
    backend_name: str
    device: str

    def search(self, queries: Sequence[str], topk: int) -> List[List[Dict[str, Any]]]: ...


@dataclass
class _PendingSearch:
    queries: tuple[str, ...]
    topk: int
    future: asyncio.Future


class AsyncBatchingRetriever:
    """Merge concurrently arriving HTTP searches into one backend call."""

    def __init__(
        self,
        backend: RetrieverBackend,
        *,
        max_queries: int = 16,
        wait_ms: float = 1.0,
        cache_size: int = 10_000,
    ) -> None:
        if max_queries <= 0:
            raise ValueError("max_queries must be greater than zero")
        if wait_ms < 0:
            raise ValueError("wait_ms cannot be negative")
        if cache_size < 0:
            raise ValueError("cache_size cannot be negative")
        self._backend = backend
        self.backend_name = backend.backend_name
        self.device = backend.device
        self.max_queries = int(max_queries)
        self.wait_seconds = float(wait_ms) / 1000.0
        self.cache_size = int(cache_size)
        self._queue: asyncio.Queue[_PendingSearch] = asyncio.Queue()
        self._worker: asyncio.Task | None = None
        self._cache: OrderedDict[tuple[str, int], List[Dict[str, Any]]] = OrderedDict()
        self._closed = False
        self._batch_count = 0
        self._backend_query_count = 0

    async def search_async(
        self, queries: Sequence[str], topk: int
    ) -> List[List[Dict[str, Any]]]:
        if self._closed:
            raise RuntimeError("retriever batcher is closed")
        cached = [self._cache_get((str(query), int(topk))) for query in queries]
        if cached and all(group is not None for group in cached):
            return [group for group in cached if group is not None]

        loop = asyncio.get_running_loop()
        future = loop.create_future()
        await self._queue.put(
            _PendingSearch(tuple(str(query) for query in queries), int(topk), future)
        )
        if self._worker is None or self._worker.done():
            self._worker = asyncio.create_task(self._run())
        return await future

    async def close(self) -> None:
        self._closed = True
        if self._worker is not None:
            self._worker.cancel()
            with suppress(asyncio.CancelledError):
                await self._worker
            self._worker = None

    def stats(self) -> Dict[str, int | float]:
        average = (
            self._backend_query_count / self._batch_count
            if self._batch_count
            else 0.0
        )
        return {
            "batches": self._batch_count,
            "backend_queries": self._backend_query_count,
            "average_batch_queries": average,
            "cache_entries": len(self._cache),
            "queued_requests": self._queue.qsize(),
        }

    async def _run(self) -> None:
        carry: _PendingSearch | None = None
        while True:
            first = carry or await self._queue.get()
            carry = None
            pending = [first]
            query_count = len(first.queries)
            deadline = asyncio.get_running_loop().time() + self.wait_seconds
            while query_count < self.max_queries:
                try:
                    if self.wait_seconds == 0:
                        item = self._queue.get_nowait()
                    else:
                        remaining = deadline - asyncio.get_running_loop().time()
                        if remaining <= 0:
                            break
                        item = await asyncio.wait_for(self._queue.get(), remaining)
                except (asyncio.QueueEmpty, asyncio.TimeoutError):
                    break
                if query_count + len(item.queries) > self.max_queries:
                    carry = item
                    break
                pending.append(item)
                query_count += len(item.queries)
            await self._execute(pending)

    async def _execute(self, pending: Sequence[_PendingSearch]) -> None:
        resolved: list[list[List[Dict[str, Any]] | None]] = [
            [None] * len(item.queries) for item in pending
        ]
        missing: OrderedDict[tuple[str, int], list[tuple[int, int]]] = OrderedDict()
        for request_index, item in enumerate(pending):
            for query_index, query in enumerate(item.queries):
                key = (query, item.topk)
                group = self._cache_get(key)
                if group is not None:
                    resolved[request_index][query_index] = group
                else:
                    missing.setdefault(key, []).append((request_index, query_index))

        try:
            if missing:
                keys = list(missing)
                backend_topk = max(topk for _query, topk in keys)
                groups = await asyncio.to_thread(
                    self._backend.search,
                    [query for query, _topk in keys],
                    backend_topk,
                )
                if len(groups) != len(keys):
                    raise RuntimeError("retriever result cardinality mismatch")
                self._batch_count += 1
                self._backend_query_count += len(keys)
                if self._batch_count % 100 == 0:
                    logging.getLogger(__name__).info(
                        "Retriever dynamic batching: batches=%d average_queries=%.2f cache=%d",
                        self._batch_count,
                        self._backend_query_count / self._batch_count,
                        len(self._cache),
                    )
                for key, group in zip(keys, groups):
                    value = list(group[: key[1]])
                    self._cache_put(key, value)
                    for request_index, query_index in missing[key]:
                        resolved[request_index][query_index] = value
            for item, result in zip(pending, resolved):
                if not item.future.cancelled():
                    item.future.set_result(
                        [group for group in result if group is not None]
                    )
        except Exception as exc:
            for item in pending:
                if not item.future.done():
                    item.future.set_exception(exc)

    def _cache_get(
        self, key: tuple[str, int]
    ) -> List[Dict[str, Any]] | None:
        if self.cache_size == 0 or key not in self._cache:
            return None
        value = self._cache.pop(key)
        self._cache[key] = value
        return value

    def _cache_put(self, key: tuple[str, int], value: List[Dict[str, Any]]) -> None:
        if self.cache_size == 0:
            return
        self._cache.pop(key, None)
        self._cache[key] = value
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)


def _query_texts(queries: Sequence[str]) -> List[str]:
    """Apply the asymmetric E5 query prefix used by Search-R1."""
    return [query if query.startswith("query: ") else f"query: {query}" for query in queries]


class LocalE5FaissRetriever:
    """Dense retrieval over a local Wikipedia corpus and precomputed FAISS index."""

    backend_name = "e5_faiss"

    def __init__(
        self,
        index_path: str | Path,
        corpus_path: str | Path,
        model_path: str | Path,
        *,
        device: str = "auto",
        faiss_gpu: bool = False,
        batch_size: int = 32,
        query_max_length: int = 256,
    ):
        # Heavy dependencies stay local to the real backend. Protocol and launcher
        # tests therefore do not need torch/FAISS installed in the policy runtime.
        import faiss
        import torch
        from datasets import load_dataset
        from transformers import AutoModel, AutoTokenizer

        self._torch = torch
        self.device = self._resolve_device(device, torch)
        self.batch_size = int(batch_size)
        self.query_max_length = int(query_max_length)

        self.tokenizer = AutoTokenizer.from_pretrained(str(model_path))
        self.model = AutoModel.from_pretrained(str(model_path))
        self.model.eval()
        self.model.to(self.device)
        if self.device == "cuda":
            self.model.half()

        index = faiss.read_index(str(index_path))
        if faiss_gpu:
            if self.device != "cuda":
                raise ValueError("--faiss-gpu requires CUDA query encoding.")
            required_gpu_apis = (
                "StandardGpuResources",
                "GpuMultipleClonerOptions",
                "index_cpu_to_gpu",
                "index_cpu_to_all_gpus",
            )
            missing_gpu_apis = [
                name for name in required_gpu_apis if not hasattr(faiss, name)
            ]
            if missing_gpu_apis:
                raise RuntimeError(
                    "The installed FAISS build has no usable GPU support; missing APIs: "
                    f"{', '.join(missing_gpu_apis)}. Reinstall the multi_hop_reasoning environment "
                    "with MULTI_HOP_REASONING_FAISS_BACKEND=gpu."
                )
            options = faiss.GpuMultipleClonerOptions()
            options.useFloat16 = True
            options.shard = True
            index = faiss.index_cpu_to_all_gpus(index, co=options)
        self.index = index
        self.corpus = load_dataset(
            "json", data_files=str(corpus_path), split="train", keep_in_memory=False
        )

    @staticmethod
    def _resolve_device(requested: str, torch_module) -> str:
        if requested == "auto":
            return "cuda" if torch_module.cuda.is_available() else "cpu"
        if requested == "cuda" and not torch_module.cuda.is_available():
            raise RuntimeError("CUDA was requested for E5, but no CUDA device is available.")
        if requested not in {"cpu", "cuda"}:
            raise ValueError("device must be one of: auto, cpu, cuda")
        return requested

    def _encode(self, queries: Sequence[str]):
        torch = self._torch
        vectors = []
        for start in range(0, len(queries), self.batch_size):
            batch = _query_texts(queries[start : start + self.batch_size])
            tokens = self.tokenizer(
                batch,
                max_length=self.query_max_length,
                padding=True,
                truncation=True,
                return_tensors="pt",
            )
            tokens = {key: value.to(self.device) for key, value in tokens.items()}
            with torch.no_grad():
                hidden = self.model(**tokens).last_hidden_state
            mask = tokens["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            vectors.append(pooled.float().cpu())
        return torch.cat(vectors, dim=0).numpy()

    def search(self, queries: Sequence[str], topk: int) -> List[List[Dict[str, Any]]]:
        if not queries:
            return []
        scores, indices = self.index.search(self._encode(queries), int(topk))
        groups: List[List[Dict[str, Any]]] = []
        for row_scores, row_indices in zip(scores, indices):
            group = []
            for score, corpus_index in zip(row_scores, row_indices):
                if int(corpus_index) < 0:
                    continue
                group.append(
                    {
                        "document": dict(self.corpus[int(corpus_index)]),
                        "score": float(score),
                    }
                )
            groups.append(group)
        return groups


def create_app(retriever: RetrieverBackend):
    from fastapi import FastAPI, HTTPException

    app = FastAPI(title="Multi-Hop Reasoning Local Retriever")

    @app.get("/health")
    def health():
        payload = {
            "status": "ok",
            "backend": retriever.backend_name,
            "device": retriever.device,
        }
        stats = getattr(retriever, "stats", None)
        if callable(stats):
            payload["batching"] = stats()
        return payload

    def parse_request(request: Dict[str, Any]):
        queries = request.get("queries")
        topk = request.get("topk", 3)
        return_scores = request.get("return_scores", True)
        if (
            not isinstance(queries, list)
            or not queries
            or any(not isinstance(query, str) or not query.strip() for query in queries)
        ):
            raise HTTPException(status_code=422, detail="queries must be non-empty strings")
        if not isinstance(topk, int) or isinstance(topk, bool) or not 1 <= topk <= 100:
            raise HTTPException(status_code=422, detail="topk must be between 1 and 100")
        if not isinstance(return_scores, bool):
            raise HTTPException(status_code=422, detail="return_scores must be boolean")
        return queries, topk, return_scores

    def response(result, return_scores, expected_count):
        if len(result) != expected_count:
            raise HTTPException(status_code=500, detail="retriever result cardinality mismatch")
        if not return_scores:
            result = [
                [{key: value for key, value in item.items() if key != "score"} for item in group]
                for group in result
            ]
        return {"result": result}

    async_search = getattr(retriever, "search_async", None)
    if callable(async_search):
        @app.post("/retrieve")
        async def retrieve(request: Dict[str, Any]):
            queries, topk, return_scores = parse_request(request)
            result = await async_search(queries, topk)
            return response(result, return_scores, len(queries))
    else:
        @app.post("/retrieve")
        def retrieve(request: Dict[str, Any]):
            queries, topk, return_scores = parse_request(request)
            result = retriever.search(queries, topk)
            return response(result, return_scores, len(queries))

    return app


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-path", required=True)
    parser.add_argument("--corpus-path", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--faiss-gpu", action="store_true")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--query-max-length", type=int, default=256)
    parser.add_argument("--dynamic-batching", action="store_true")
    parser.add_argument("--dynamic-batch-max-queries", type=int, default=16)
    parser.add_argument("--dynamic-batch-wait-ms", type=float, default=1.0)
    parser.add_argument("--cache-size", type=int, default=0)
    return parser.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    for label, path in (("index", args.index_path), ("corpus", args.corpus_path)):
        if not Path(path).is_file():
            raise FileNotFoundError(f"Local retriever {label} file does not exist: {path}")
    retriever: RetrieverBackend = LocalE5FaissRetriever(
        args.index_path,
        args.corpus_path,
        args.model_path,
        device=args.device,
        faiss_gpu=args.faiss_gpu,
        batch_size=args.batch_size,
        query_max_length=args.query_max_length,
    )
    if args.dynamic_batching:
        retriever = AsyncBatchingRetriever(
            retriever,
            max_queries=args.dynamic_batch_max_queries,
            wait_ms=args.dynamic_batch_wait_ms,
            cache_size=args.cache_size,
        )
    import uvicorn

    uvicorn.run(create_app(retriever), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
