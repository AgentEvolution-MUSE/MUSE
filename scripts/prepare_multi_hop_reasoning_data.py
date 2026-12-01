"""Build compact random-access Multi-Hop Reasoning files from downloaded datasets."""

from __future__ import annotations

import argparse
import codecs
import json
from pathlib import Path
from typing import Dict, Iterable, Iterator


def iter_json_array(path: Path, chunk_size: int = 1024 * 1024) -> Iterator[Dict]:
    """Stream a top-level JSON array without loading the source file into RAM."""
    decoder = json.JSONDecoder()
    utf8_decoder = codecs.getincrementaldecoder("utf-8")()
    buffer = ""
    position = 0
    started = False
    with path.open("rb") as handle:
        eof = False
        while not eof:
            raw = handle.read(chunk_size)
            eof = not raw
            buffer += utf8_decoder.decode(raw, final=eof)
            while True:
                while position < len(buffer) and buffer[position] in " \r\n\t,":
                    position += 1
                if not started:
                    if position >= len(buffer):
                        break
                    if buffer[position] != "[":
                        raise ValueError(f"Expected a top-level JSON array: {path}")
                    started = True
                    position += 1
                    continue
                if position < len(buffer) and buffer[position] == "]":
                    return
                try:
                    row, end = decoder.raw_decode(buffer, position)
                except json.JSONDecodeError:
                    break
                if not isinstance(row, dict):
                    raise ValueError(f"Dataset rows must be objects: {path}")
                yield row
                position = end
            if position:
                buffer = buffer[position:]
                position = 0
    raise ValueError(f"Truncated JSON array: {path}")


def iter_rows(path: Path) -> Iterable[Dict]:
    if path.suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)
        return
    yield from iter_json_array(path)


def extract_answers(row: Dict) -> list[str]:
    values = []
    answer = row.get("answer", row.get("answer_text"))
    values.extend(answer if isinstance(answer, list) else [answer])
    golden_answers = row.get("golden_answers", [])
    if isinstance(golden_answers, list):
        values.extend(golden_answers)
    for key in ("answer_aliases", "aliases"):
        aliases = row.get(key, [])
        if isinstance(aliases, list):
            values.extend(aliases)
    output = []
    for value in values:
        if value is None:
            continue
        text = str(value).strip()
        if text and text not in output:
            output.append(text)
    return output


def prepare(source: Path, dataset: str, split: str) -> tuple[Path, Path, int]:
    output = source.with_name(f"{split}.qa.jsonl")
    index_path = source.with_name(f"{split}.qa.index.json")
    offsets = {}
    count = 0
    with output.open("wb") as handle:
        for count, row in enumerate(iter_rows(source), 1):
            raw_id = row.get("_id", row.get("id", row.get("question_id", count - 1)))
            task_id = f"{dataset}:{split}:{raw_id}"
            compact = {
                "task_id": task_id,
                "dataset": dataset,
                "split": split,
                "question": str(row.get("question", row.get("question_text", ""))).strip(),
                "answers": extract_answers(row),
            }
            if not compact["question"]:
                raise ValueError(f"Record {raw_id!r} has no question")
            payload = (json.dumps(compact, ensure_ascii=False) + "\n").encode("utf-8")
            offset = handle.tell()
            handle.write(payload)
            offsets[task_id] = [offset, len(payload)]
    with index_path.open("w", encoding="utf-8") as handle:
        json.dump(offsets, handle, ensure_ascii=False)
    return output, index_path, count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", required=True)
    args = parser.parse_args()
    output, index_path, count = prepare(args.source, args.dataset.lower(), args.split.lower())
    print(json.dumps({"records": count, "data": str(output), "index": str(index_path)}))


if __name__ == "__main__":
    main()
