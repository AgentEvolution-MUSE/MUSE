"""Download E5 assets for the lightweight or full Wiki-18 retriever profile."""

from __future__ import annotations

import argparse
import gzip
from pathlib import Path
import shutil


INDEX_REPO = "PeterJinGo/wiki-18-e5-index"
CORPUS_REPO = "PeterJinGo/wiki-18-corpus"
MODEL_REPO = "intfloat/e5-base-v2"


def _merge(parts: list[Path], destination: Path) -> None:
    temporary = destination.with_suffix(destination.suffix + ".partial")
    with temporary.open("wb") as output:
        for part in parts:
            with part.open("rb") as source:
                shutil.copyfileobj(source, output, length=16 * 1024 * 1024)
    temporary.replace(destination)


def _decompress(source: Path, destination: Path) -> None:
    temporary = destination.with_suffix(destination.suffix + ".partial")
    with gzip.open(source, "rb") as compressed, temporary.open("wb") as output:
        shutil.copyfileobj(compressed, output, length=16 * 1024 * 1024)
    temporary.replace(destination)


def download(
    output_dir: Path,
    keep_archives: bool = False,
    profile: str = "multihop_sq8",
) -> None:
    try:
        from huggingface_hub import hf_hub_download, snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is required; run the Multi-Hop Reasoning install.sh first."
        ) from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    if profile == "wiki18_flat":
        index_path = output_dir / "e5_Flat.index"
        if not index_path.exists():
            parts = [
                Path(
                    hf_hub_download(
                        repo_id=INDEX_REPO,
                        filename=name,
                        repo_type="dataset",
                        local_dir=output_dir,
                    )
                )
                for name in ("part_aa", "part_ab")
            ]
            _merge(parts, index_path)
            if not keep_archives:
                for path in parts:
                    path.unlink(missing_ok=True)

        corpus_path = output_dir / "wiki-18.jsonl"
        if not corpus_path.exists():
            archive = Path(
                hf_hub_download(
                    repo_id=CORPUS_REPO,
                    filename="wiki-18.jsonl.gz",
                    repo_type="dataset",
                    local_dir=output_dir,
                )
            )
            _decompress(archive, corpus_path)
            if not keep_archives:
                archive.unlink(missing_ok=True)
        print(f"Index:  {index_path}")
        print(f"Corpus: {corpus_path}")

    snapshot_download(
        repo_id=MODEL_REPO,
        local_dir=output_dir / "e5-base-v2",
    )

    print(f"Model:  {output_dir / 'e5-base-v2'}")
    if profile == "multihop_sq8":
        print("Next: python scripts/build_multi_hop_reasoning_retriever.py")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/multi_hop_reasoning/retriever_multihop"),
    )
    parser.add_argument(
        "--profile",
        choices=("multihop_sq8", "wiki18_flat"),
        default="multihop_sq8",
    )
    parser.add_argument("--keep-archives", action="store_true")
    args = parser.parse_args(argv)
    download(args.output_dir, keep_archives=args.keep_archives, profile=args.profile)


if __name__ == "__main__":
    main()
