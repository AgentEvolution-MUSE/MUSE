"""Verify the standalone Multi-Hop Reasoning runtime, FAISS backend, and retriever assets."""

from __future__ import annotations

import argparse
from importlib import metadata
from pathlib import Path
import platform
import sys
from typing import Mapping, Optional


EXPECTED_VERSIONS = {
    "datasets": "3.2.0",
    "fastapi": "0.115.6",
    "huggingface-hub": "0.27.1",
    "numpy": "1.26.4",
    "pydantic": "2.10.4",
    "ray": "2.40.0",
    "requests": "2.32.3",
    "torch": "2.5.1",
    "tqdm": "4.67.1",
    "transformers": "4.47.1",
    "uvicorn": "0.34.0",
}
EXPECTED_COMPILED_CUDA = "12.1"
EXPECTED_FAISS_VERSION = "1.8.0"
REQUIRED_FAISS_GPU_APIS = (
    "StandardGpuResources",
    "GpuMultipleClonerOptions",
    "index_cpu_to_gpu",
    "index_cpu_to_all_gpus",
)


def validate_environment(
    installed_versions: Mapping[str, Optional[str]],
    compiled_cuda: Optional[str],
    faiss_backend: str,
) -> list[str]:
    """Return all dependency mismatches instead of stopping at the first one."""
    errors = []
    for package, expected in EXPECTED_VERSIONS.items():
        actual = installed_versions.get(package)
        if actual != expected:
            errors.append(f"{package}: expected {expected}, found {actual or 'missing'}")
    if faiss_backend == "gpu" and compiled_cuda != EXPECTED_COMPILED_CUDA:
        errors.append(
            "PyTorch compiled CUDA: expected "
            f"{EXPECTED_COMPILED_CUDA}, found {compiled_cuda or 'none'}"
        )
    return errors


def validate_faiss_module(faiss_module, faiss_backend: str) -> list[str]:
    errors = []
    actual_version = getattr(faiss_module, "__version__", None)
    if actual_version != EXPECTED_FAISS_VERSION:
        errors.append(
            f"faiss: expected {EXPECTED_FAISS_VERSION}, "
            f"found {actual_version or 'unknown'}"
        )
    if faiss_backend == "gpu":
        for name in REQUIRED_FAISS_GPU_APIS:
            if not hasattr(faiss_module, name):
                errors.append(f"faiss GPU API missing: {name}")
    return errors


def run_faiss_gpu_smoke(faiss_module, numpy_module) -> None:
    """Move a two-vector FlatIP index to GPU 0 and perform one real search."""
    vectors = numpy_module.asarray([[1.0, 0.0], [0.0, 1.0]], dtype="float32")
    cpu_index = faiss_module.IndexFlatIP(2)
    resources = faiss_module.StandardGpuResources()
    gpu_index = faiss_module.index_cpu_to_gpu(resources, 0, cpu_index)
    gpu_index.add(vectors)
    scores, indices = gpu_index.search(vectors[:1], 1)
    if int(indices[0, 0]) != 0 or float(scores[0, 0]) < 0.99:
        raise RuntimeError("FAISS GPU smoke search returned an unexpected nearest neighbor")


def validate_assets(
    faiss_module,
    index_path: Path,
    corpus_path: Path,
    model_path: Path,
    expected_dimension: int,
) -> list[str]:
    errors = []
    if not index_path.is_file():
        errors.append(f"retriever index missing: {index_path}")
    if not corpus_path.is_file():
        errors.append(f"retriever corpus missing: {corpus_path}")
    if not model_path.is_dir():
        errors.append(f"retriever model missing: {model_path}")
    if index_path.is_file():
        try:
            index = faiss_module.read_index(str(index_path))
            if int(index.ntotal) <= 0:
                errors.append(f"retriever index is empty: {index_path}")
            if int(index.d) != expected_dimension:
                errors.append(
                    f"retriever index dimension: expected {expected_dimension}, "
                    f"found {index.d}"
                )
        except Exception as exc:
            errors.append(f"retriever index cannot be read: {exc}")
    return errors


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faiss-backend", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--index-path", type=Path)
    parser.add_argument("--corpus-path", type=Path)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--expected-dimension", type=int, default=768)
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = _parse_args(argv)
    asset_args = (args.index_path, args.corpus_path, args.model_path)
    if any(asset_args) and not all(asset_args):
        raise SystemExit(
            "--index-path, --corpus-path, and --model-path must be supplied together"
        )

    import numpy
    import torch

    try:
        import faiss
    except ImportError as exc:
        libc_name, libc_version = platform.libc_ver()
        raise SystemExit(
            "FAISS import failed. This usually means a mixed CPU/GPU install or an "
            "incompatible host glibc. Recreate multi_hop_reasoning with install.sh; do not copy "
            f"libfaiss.so between environments. Host libc={libc_name} {libc_version}. "
            f"Original error: {exc}"
        ) from exc

    installed = {}
    for package in EXPECTED_VERSIONS:
        try:
            installed[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            installed[package] = None

    errors = validate_environment(installed, torch.version.cuda, args.faiss_backend)
    errors.extend(validate_faiss_module(faiss, args.faiss_backend))
    if args.faiss_backend == "gpu" and not torch.cuda.is_available():
        errors.append("CUDA is not available to PyTorch")
    if all(asset_args):
        errors.extend(
            validate_assets(
                faiss,
                args.index_path,
                args.corpus_path,
                args.model_path,
                args.expected_dimension,
            )
        )
    if errors:
        details = "\n  - ".join(errors)
        raise SystemExit(f"Multi-Hop Reasoning environment verification failed:\n  - {details}")

    if args.faiss_backend == "gpu":
        run_faiss_gpu_smoke(faiss, numpy)

    libc_name, libc_version = platform.libc_ver()
    print(f"Python: {sys.version.split()[0]}")
    print(f"Host libc: {libc_name} {libc_version}")
    print(f"PyTorch: {torch.__version__}; compiled CUDA: {torch.version.cuda}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"FAISS: {faiss.__version__}; module: {faiss.__file__}")
    print(f"FAISS backend verified: {args.faiss_backend}")
    if all(asset_args):
        print("Retriever assets verified")
    print("MULTI_HOP_REASONING_ENVIRONMENT_OK")


if __name__ == "__main__":
    main()
