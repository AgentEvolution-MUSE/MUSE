"""Build an E5 FlatIP or compact SQ8 index for the multi-hop QA corpora."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any, Callable, Dict, Iterable, Iterator, Sequence, Tuple

from tqdm.auto import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.prepare_multi_hop_reasoning_data import iter_rows


DEFAULT_SOURCES = (
    "2wikimultihopqa/train.json",
    "2wikimultihopqa/dev.json",
    "hotpotqa/dev.json",
    "musique/validation.jsonl",
)


def iter_passages(row: Dict) -> Iterator[Tuple[str, str]]:
    """Normalize 2Wiki/Hotpot ``context`` and MuSiQue ``contexts`` rows."""
    contexts = row.get("context", row.get("contexts", []))
    if not isinstance(contexts, list):
        return
    for context in contexts:
        title = ""
        text = ""
        if isinstance(context, (list, tuple)) and len(context) >= 2:
            title = str(context[0]).strip()
            sentences = context[1]
            if isinstance(sentences, list):
                text = " ".join(str(sentence).strip() for sentence in sentences)
            else:
                text = str(sentences).strip()
        elif isinstance(context, dict):
            title = str(
                context.get("wikipedia_title", context.get("title", ""))
            ).strip()
            text = str(
                context.get(
                    "paragraph_text",
                    context.get("text", context.get("contents", "")),
                )
            ).strip()
        text = " ".join(text.split())
        if title and text:
            yield title, text


def build_corpus(
    sources: Sequence[Path], output: Path, *, show_progress: bool = True
) -> int:
    """Pool all candidate passages without retaining every passage in memory."""
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".partial")
    seen: set[bytes] = set()
    count = 0
    progress = tqdm(
        desc="Building corpus",
        unit="passage",
        disable=not show_progress,
        dynamic_ncols=True,
    )
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            for source in sources:
                if not source.is_file():
                    raise FileNotFoundError(f"Multi-hop corpus source is missing: {source}")
                for row in iter_rows(source):
                    for title, text in iter_passages(row):
                        digest = hashlib.sha1(
                            f"{title}\0{text}".encode("utf-8")
                        ).digest()
                        if digest in seen:
                            continue
                        seen.add(digest)
                        document = {
                            "id": count,
                            "title": title,
                            "text": text,
                            "contents": f"{title}\n{text}",
                        }
                        handle.write(json.dumps(document, ensure_ascii=False) + "\n")
                        count += 1
                        progress.update()
    finally:
        progress.close()
    temporary.replace(output)
    return count


def _iter_corpus_texts(corpus_path: Path) -> Iterator[str]:
    with corpus_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                document = json.loads(line)
                yield f"passage: {document['title']} {document['text']}"


def _batches(values: Iterable[str], batch_size: int) -> Iterator[list[str]]:
    batch = []
    for value in values:
        batch.append(value)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def resolve_device(requested: str, torch_module) -> str:
    """Resolve and validate CPU, automatic CUDA, or a logical CUDA index."""
    if requested == "auto":
        return "cuda" if torch_module.cuda.is_available() else "cpu"
    if requested == "cpu":
        return requested
    match = re.fullmatch(r"cuda(?::(\d+))?", requested)
    if match is None:
        raise ValueError("device must be auto, cpu, cuda, or cuda:N")
    if not torch_module.cuda.is_available():
        raise RuntimeError("CUDA was requested, but no CUDA device is available.")
    if match.group(1) is not None:
        index = int(match.group(1))
        count = int(torch_module.cuda.device_count())
        if index >= count:
            raise ValueError(
                f"CUDA device index {index} is out of range; {count} logical device(s) visible."
            )
    return requested


def encode_batches(
    batches: Iterable[list[str]],
    encode: Callable[[list[str]], Any],
    *,
    desc: str,
    total: int,
    show_progress: bool,
    progress_factory=tqdm,
) -> Iterator[Any]:
    """Encode batches while reporting phase-level progress and ETA."""
    progress = progress_factory(
        batches,
        desc=desc,
        total=total,
        unit="batch",
        disable=not show_progress,
        dynamic_ncols=True,
    )
    for batch in progress:
        yield encode(batch)


def _count_corpus_entries(corpus_path: Path) -> int:
    with corpus_path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def create_index(
    faiss_module,
    dimension: int,
    index_type: str,
    training_vectors=None,
):
    """Create the exact CPU index that will be serialized to disk."""
    if index_type == "flat":
        return faiss_module.IndexFlatIP(dimension)
    if index_type != "sq8":
        raise ValueError("index_type must be flat or sq8")
    if training_vectors is None:
        raise ValueError("SQ8 index construction requires training vectors")
    index = faiss_module.IndexScalarQuantizer(
        dimension,
        faiss_module.ScalarQuantizer.QT_8bit,
        faiss_module.METRIC_INNER_PRODUCT,
    )
    index.train(training_vectors)
    return index


def build_index(
    corpus_path: Path,
    index_path: Path,
    model_path: str | Path,
    *,
    index_type: str = "sq8",
    device: str = "auto",
    batch_size: int = 128,
    train_samples: int = 20_000,
    show_progress: bool = True,
) -> int:
    """Build an exhaustive FlatIP or scalar-quantized inner-product index."""
    import faiss
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    resolved_device = resolve_device(device, torch)
    print(f"E5 encoding device: {resolved_device}")
    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    model = AutoModel.from_pretrained(str(model_path)).eval().to(resolved_device)
    if resolved_device.startswith("cuda"):
        model.half()

    def encode(texts: list[str]):
        tokens = tokenizer(
            texts,
            max_length=256,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        tokens = {key: value.to(resolved_device) for key, value in tokens.items()}
        with torch.no_grad():
            hidden = model(**tokens).last_hidden_state
        mask = tokens["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
        return pooled.float().cpu().numpy().astype(np.float32, copy=False)

    index = None
    if index_type == "sq8":
        training_texts = []
        for text in _iter_corpus_texts(corpus_path):
            training_texts.append(text)
            if len(training_texts) >= train_samples:
                break
        if not training_texts:
            raise ValueError(f"Cannot build an index from an empty corpus: {corpus_path}")
        training_batch_count = (len(training_texts) + batch_size - 1) // batch_size
        training_vectors = np.concatenate(
            list(
                encode_batches(
                    _batches(training_texts, batch_size),
                    encode,
                    desc="Encoding SQ8 training sample",
                    total=training_batch_count,
                    show_progress=show_progress,
                )
            ),
            axis=0,
        )
        index = create_index(
            faiss, int(training_vectors.shape[1]), "sq8", training_vectors
        )

    corpus_count = _count_corpus_entries(corpus_path)
    corpus_batch_count = (corpus_count + batch_size - 1) // batch_size
    count = 0
    batches = _batches(_iter_corpus_texts(corpus_path), batch_size)
    for vectors in encode_batches(
        batches,
        encode,
        desc="Encoding full corpus",
        total=corpus_batch_count,
        show_progress=show_progress,
    ):
        if index is None:
            index = create_index(faiss, int(vectors.shape[1]), "flat")
        index.add(vectors)
        count += len(vectors)
    if index is None:
        raise ValueError(f"Cannot build an index from an empty corpus: {corpus_path}")
    temporary = index_path.with_suffix(index_path.suffix + ".partial")
    faiss.write_index(index, str(temporary))
    temporary.replace(index_path)
    return count


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/multi_hop_reasoning"))
    parser.add_argument(
        "--retriever-root",
        type=Path,
        default=Path("data/multi_hop_reasoning/retriever_multihop"),
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="E5 encoding device: auto, cpu, cuda, or a logical device such as cuda:1",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--train-samples", type=int, default=20_000)
    parser.add_argument(
        "--index-type",
        choices=("flat", "sq8"),
        default="flat",
        help="flat is required by the current GPU retriever configs; sq8 saves disk/RAM",
    )
    parser.add_argument("--rebuild-corpus", action="store_true")
    parser.add_argument(
        "--no-progress", action="store_true", help="Disable tqdm progress bars"
    )
    args = parser.parse_args(argv)

    root = args.retriever_root
    corpus_path = root / "multihop_corpus.jsonl"
    index_path = root / f"multihop_e5_{args.index_type}.index"
    model_path = root / "e5-base-v2"
    sources = [args.data_root / relative for relative in DEFAULT_SOURCES]
    if args.rebuild_corpus or not corpus_path.is_file():
        count = build_corpus(sources, corpus_path, show_progress=not args.no_progress)
        print(f"Corpus: {count} unique passages -> {corpus_path}")
    if not model_path.is_dir():
        raise FileNotFoundError(
            f"Local E5 model is missing: {model_path}. Run "
            "scripts/download_multi_hop_reasoning_retriever.py first."
        )
    count = build_index(
        corpus_path,
        index_path,
        model_path,
        index_type=args.index_type,
        device=args.device,
        batch_size=args.batch_size,
        train_samples=args.train_samples,
        show_progress=not args.no_progress,
    )
    print(f"{args.index_type.upper()} index: {count} passages -> {index_path}")


if __name__ == "__main__":
    main()
