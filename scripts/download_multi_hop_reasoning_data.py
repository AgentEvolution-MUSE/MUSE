"""Download and prepare the minimal Multi-Hop Reasoning dataset bundle."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.prepare_multi_hop_reasoning_data import prepare


TWO_WIKI_URL = "https://www.dropbox.com/s/ms2m13252h6xubs/data_ids_april7.zip?dl=1"
HOTPOT_URLS = (
    "http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json",
    "https://huggingface.co/datasets/namlh2004/hotpotqa/resolve/main/hotpot_dev_distractor_v1.json?download=true",
)
MUSIQUE_DEV_URL = (
    "https://drive.usercontent.google.com/download?"
    "id=1TRXU68wveSehVbQrRRtWsUsFkKUF43QS&export=download&confirm=t"
)
FLASHRAG_BASE = (
    "https://huggingface.co/datasets/RUC-NLPIR/FlashRAG_datasets/resolve/main"
)
NQ_TRAIN_URL = f"{FLASHRAG_BASE}/nq/train.jsonl?download=true"
TRIVIAQA_TRAIN_URL = f"{FLASHRAG_BASE}/triviaqa/train.jsonl?download=true"


def download(urls: str | tuple[str, ...], target: Path) -> None:
    if target.is_file() and target.stat().st_size:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    candidates = (urls,) if isinstance(urls, str) else urls
    last_error = None
    for url in candidates:
        try:
            request = Request(url, headers={"User-Agent": "MUSE dataset downloader"})
            with urlopen(request, timeout=120) as response, target.open("wb") as handle:
                shutil.copyfileobj(response, handle, length=1024 * 1024)
            return
        except Exception as exc:  # network fallbacks are reported after all mirrors fail
            last_error = exc
            target.unlink(missing_ok=True)
    raise RuntimeError(f"Could not download {target.name}: {last_error}")


def safe_extract(zip_path: Path, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    target_root = target.resolve()
    with ZipFile(zip_path) as archive:
        for member in archive.infolist():
            destination = (target / member.filename).resolve()
            if target_root not in destination.parents and destination != target_root:
                raise ValueError(f"Unsafe archive member: {member.filename}")
        archive.extractall(target)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/multi_hop_reasoning"))
    parser.add_argument(
        "--include-single-hop",
        action="store_true",
        help="Also download the legacy NQ and TriviaQA training splits.",
    )
    args = parser.parse_args()
    root = args.root
    archive = root / "_archives" / "2wikimultihopqa.zip"
    two_wiki = root / "2wikimultihopqa"
    hotpot = root / "hotpotqa" / "dev.json"
    musique = root / "musique" / "validation.jsonl"
    nq_train = root / "nq" / "train.jsonl"
    triviaqa_train = root / "triviaqa" / "train.jsonl"

    download(TWO_WIKI_URL, archive)
    if not (two_wiki / "train.json").is_file():
        safe_extract(archive, two_wiki)
    download(HOTPOT_URLS, hotpot)
    download(MUSIQUE_DEV_URL, musique)
    if args.include_single_hop:
        download(NQ_TRAIN_URL, nq_train)
        download(TRIVIAQA_TRAIN_URL, triviaqa_train)

    jobs = [
        (two_wiki / "train.json", "2wikimultihopqa", "train"),
        (two_wiki / "dev.json", "2wikimultihopqa", "dev"),
        (hotpot, "hotpotqa", "dev"),
        (musique, "musique", "validation"),
    ]
    if args.include_single_hop:
        jobs.extend(
            (
                (nq_train, "nq", "train"),
                (triviaqa_train, "triviaqa", "train"),
            )
        )
    for source, dataset, split in jobs:
        output, index, count = prepare(source, dataset, split)
        print(f"{dataset}/{split}: {count} records -> {output} ({index.name})")


if __name__ == "__main__":
    main()
