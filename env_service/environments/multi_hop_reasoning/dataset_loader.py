"""Local dataset loader with an explicit public/private label boundary."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple


_SPLIT_ALIASES = {
    "val": ("val", "validation", "dev"),
    "validation": ("validation", "dev", "val"),
    "dev": ("dev", "validation", "val"),
    "train": ("train",),
    "test": ("test",),
}


@dataclass(frozen=True)
class QaRecord:
    task_id: str
    dataset: str
    split: str
    question: str
    answers: Tuple[str, ...]
    metadata: Dict[str, Any]

    def public_info(self) -> Dict[str, str]:
        return {
            "task_id": self.task_id,
            "dataset": self.dataset,
            "split": self.split,
            "question": self.question,
        }


class MultiHopReasoningDataset:
    """Read a 2Wiki, HotpotQA, or MuSiQue JSON/JSONL split from disk."""

    def __init__(self, root: str | Path, dataset: str, split: str):
        self.root = Path(root)
        self.dataset = dataset.lower()
        self.split = split.lower()
        path = self._find_split_file()
        self._prepared_path = None
        self._offsets = None
        if path.name.endswith(".qa.jsonl"):
            index_path = path.with_name(path.name.replace(".qa.jsonl", ".qa.index.json"))
            if not index_path.is_file():
                raise FileNotFoundError(f"Prepared Multi-Hop Reasoning index is missing: {index_path}")
            self._prepared_path = path
            with index_path.open("r", encoding="utf-8") as handle:
                self._offsets = json.load(handle)
            self._records = []
            self._by_id = {}
        else:
            self._records = self._parse_rows(self._read_rows(path))
            self._by_id = {record.task_id: record for record in self._records}

    def _find_split_file(self) -> Path:
        names = _SPLIT_ALIASES.get(self.split, (self.split,))
        # Prefer the namespaced layout when multiple datasets share one root.
        roots = [self.root / self.dataset, self.root]
        candidates: List[Path] = []
        for base in roots:
            for name in names:
                candidates.extend((
                    base / f"{name}.qa.jsonl",
                    base / f"{name}.json",
                    base / f"{name}.jsonl",
                ))
        for path in candidates:
            if path.is_file():
                return path
        shown = ", ".join(str(path) for path in candidates)
        raise FileNotFoundError(f"No Multi-Hop Reasoning split file found. Tried: {shown}")

    @staticmethod
    def _read_rows(path: Path) -> List[Dict[str, Any]]:
        if path.suffix == ".jsonl":
            with path.open("r", encoding="utf-8") as handle:
                return [json.loads(line) for line in handle if line.strip()]
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if isinstance(data, dict):
            data = data.get("data", data.get("examples", []))
        if not isinstance(data, list):
            raise ValueError(f"Dataset file must contain a list of records: {path}")
        return data

    def _parse_rows(self, rows: Iterable[Dict[str, Any]]) -> List[QaRecord]:
        parsed = []
        for index, row in enumerate(rows):
            raw_id = row.get("_id", row.get("id", row.get("question_id", index)))
            question = str(row.get("question", row.get("question_text", ""))).strip()
            if not question:
                raise ValueError(f"Record {raw_id!r} has no question.")
            answers = self._extract_answers(row)
            task_id = f"{self.dataset}:{self.split}:{raw_id}"
            parsed.append(QaRecord(task_id, self.dataset, self.split, question, answers, dict(row)))
        return parsed

    @staticmethod
    def _extract_answers(row: Dict[str, Any]) -> Tuple[str, ...]:
        values: List[Any] = []
        answer = row.get("answer", row.get("answer_text"))
        if isinstance(answer, list):
            values.extend(answer)
        elif answer is not None:
            values.append(answer)
        golden_answers = row.get("golden_answers", [])
        if isinstance(golden_answers, list):
            values.extend(golden_answers)
        for key in ("answer_aliases", "aliases"):
            aliases = row.get(key, [])
            if isinstance(aliases, list):
                values.extend(aliases)
        unique = []
        for value in values:
            text = str(value).strip()
            if text and text not in unique:
                unique.append(text)
        return tuple(unique)

    def task_ids(self) -> List[str]:
        if self._offsets is not None:
            return list(self._offsets)
        return [record.task_id for record in self._records]

    def get(self, task_id: str) -> QaRecord:
        if self._offsets is not None:
            key = self._resolve_indexed_task_id(task_id)
            offset, length = self._offsets[key]
            with self._prepared_path.open("rb") as handle:
                handle.seek(offset)
                row = json.loads(handle.read(length).decode("utf-8"))
            return QaRecord(
                row["task_id"],
                row["dataset"],
                row["split"],
                row["question"],
                tuple(row.get("answers", [])),
                {},
            )
        if task_id in self._by_id:
            return self._by_id[task_id]
        suffix = f":{task_id}"
        matches = [record for key, record in self._by_id.items() if key.endswith(suffix)]
        if len(matches) == 1:
            return matches[0]
        raise KeyError(f"Unknown Multi-Hop Reasoning task_id: {task_id}")

    def _resolve_indexed_task_id(self, task_id: str) -> str:
        if task_id in self._offsets:
            return task_id
        suffix = f":{task_id}"
        matches = [key for key in self._offsets if key.endswith(suffix)]
        if len(matches) == 1:
            return matches[0]
        raise KeyError(f"Unknown Multi-Hop Reasoning task_id: {task_id}")


def dataset_and_split_from_task_id(task_id: str) -> Tuple[str, str]:
    """Return the dataset routing fields embedded in a namespaced task ID."""
    parts = str(task_id).split(":", 2)
    if len(parts) != 3 or not parts[0] or not parts[1]:
        raise ValueError(
            "Multi-Hop Reasoning task IDs must use '<dataset>:<split>:<record-id>'."
        )
    return parts[0].lower(), parts[1].lower()


def get_multi_hop_reasoning_task_ids(
    root: str | Path,
    split: str,
    *,
    dataset: str = "2wikimultihopqa",
    train_datasets: Sequence[str] = (),
) -> List[str]:
    """Resolve either the SIOP train mixture or one dataset-qualified split."""
    split = str(split).lower()
    if "/" in split:
        selected_dataset, selected_split = split.split("/", 1)
        if not selected_dataset or not selected_split:
            raise ValueError(f"Invalid Multi-Hop Reasoning profile split: {split}")
        return MultiHopReasoningDataset(root, selected_dataset, selected_split).task_ids()

    selected_datasets = list(train_datasets) if split == "train" else []
    if not selected_datasets:
        selected_datasets = [dataset]
    task_ids: List[str] = []
    for selected_dataset in selected_datasets:
        task_ids.extend(MultiHopReasoningDataset(root, selected_dataset, split).task_ids())
    return task_ids
