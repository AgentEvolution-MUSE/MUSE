"""Supervise the Multi-Hop Reasoning EnvService and its optional local retriever."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from typing import Optional
from urllib.error import URLError
from urllib.parse import urlparse, urlunparse
from urllib.request import urlopen


def _bool_env(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean value, got {value!r}")


def _local_path(project_root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else project_root / path


@dataclass(frozen=True)
class RetrieverSettings:
    url: str
    health_url: str
    host: str
    port: int
    managed: bool
    index_path: Path
    corpus_path: Path
    model_path: Path
    device: str
    faiss_gpu: bool
    startup_timeout: float
    batch_size: int
    dynamic_batching: bool
    dynamic_batch_max_queries: int
    dynamic_batch_wait_ms: float
    cache_size: int

    @classmethod
    def from_env(cls, project_root: Path) -> "RetrieverSettings":
        configured_url = os.environ.get("MULTI_HOP_REASONING_RETRIEVER_URL")
        retriever_host = os.environ.get("MULTI_HOP_REASONING_RETRIEVER_HOST", "127.0.0.1")
        retriever_port = int(os.environ.get("MULTI_HOP_REASONING_RETRIEVER_PORT", "8000"))
        url = configured_url or f"http://{retriever_host}:{retriever_port}/retrieve"
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError(f"Invalid MULTI_HOP_REASONING_RETRIEVER_URL: {url}")
        health_url = urlunparse(parsed._replace(path="/health", query="", fragment=""))
        retriever_root = _local_path(
            project_root,
            os.environ.get(
                "MULTI_HOP_REASONING_RETRIEVER_ROOT",
                "data/multi_hop_reasoning/retriever_multihop",
            ),
        )
        profile = os.environ.get("MULTI_HOP_REASONING_RETRIEVER_PROFILE", "multihop_sq8")
        profile_files = {
            "multihop_sq8": ("multihop_e5_sq8.index", "multihop_corpus.jsonl"),
            "wiki18_flat": ("e5_Flat.index", "wiki-18.jsonl"),
        }
        if profile not in profile_files:
            raise ValueError(
                "MULTI_HOP_REASONING_RETRIEVER_PROFILE must be multihop_sq8 or wiki18_flat"
            )
        default_index, default_corpus = profile_files[profile]
        return cls(
            url=url,
            health_url=health_url,
            host=parsed.hostname,
            port=parsed.port or (443 if parsed.scheme == "https" else 80),
            managed=_bool_env("MULTI_HOP_REASONING_RETRIEVER_MANAGED", True),
            index_path=_local_path(
                project_root,
                os.environ.get(
                    "MULTI_HOP_REASONING_RETRIEVER_INDEX_PATH",
                    str(retriever_root / default_index),
                ),
            ),
            corpus_path=_local_path(
                project_root,
                os.environ.get(
                    "MULTI_HOP_REASONING_RETRIEVER_CORPUS_PATH",
                    str(retriever_root / default_corpus),
                ),
            ),
            model_path=_local_path(
                project_root,
                os.environ.get(
                    "MULTI_HOP_REASONING_RETRIEVER_MODEL_PATH",
                    str(
                        retriever_root
                        / os.environ.get("MULTI_HOP_REASONING_RETRIEVER_MODEL", "e5-base-v2")
                    ),
                ),
            ),
            device=os.environ.get("MULTI_HOP_REASONING_RETRIEVER_DEVICE", "auto"),
            faiss_gpu=_bool_env("MULTI_HOP_REASONING_RETRIEVER_FAISS_GPU", False),
            startup_timeout=float(
                os.environ.get("MULTI_HOP_REASONING_RETRIEVER_STARTUP_TIMEOUT", "600")
            ),
            batch_size=int(os.environ.get("MULTI_HOP_REASONING_RETRIEVER_BATCH_SIZE", "32")),
            dynamic_batching=_bool_env(
                "MULTI_HOP_REASONING_RETRIEVER_DYNAMIC_BATCHING", False
            ),
            dynamic_batch_max_queries=int(
                os.environ.get("MULTI_HOP_REASONING_RETRIEVER_DYNAMIC_BATCH_MAX_QUERIES", "16")
            ),
            dynamic_batch_wait_ms=float(
                os.environ.get("MULTI_HOP_REASONING_RETRIEVER_DYNAMIC_BATCH_WAIT_MS", "1")
            ),
            cache_size=int(os.environ.get("MULTI_HOP_REASONING_RETRIEVER_CACHE_SIZE", "0")),
        )

    def command(self, python_executable: str) -> list[str]:
        command = [
            python_executable,
            "-m",
            "env_service.environments.multi_hop_reasoning.retriever_server",
            "--index-path",
            str(self.index_path),
            "--corpus-path",
            str(self.corpus_path),
            "--model-path",
            str(self.model_path),
            "--host",
            self.host,
            "--port",
            str(self.port),
            "--device",
            self.device,
            "--batch-size",
            str(self.batch_size),
            "--dynamic-batch-max-queries",
            str(self.dynamic_batch_max_queries),
            "--dynamic-batch-wait-ms",
            str(self.dynamic_batch_wait_ms),
            "--cache-size",
            str(self.cache_size),
        ]
        if self.dynamic_batching:
            command.append("--dynamic-batching")
        if self.faiss_gpu:
            command.append("--faiss-gpu")
        return command


def _healthy(url: str, timeout: float = 2.0) -> bool:
    try:
        with urlopen(url, timeout=timeout) as response:
            return response.status == 200
    except (URLError, TimeoutError, OSError):
        return False


def _port_open(host: str, port: int, timeout: float = 0.5) -> bool:
    probe_host = "127.0.0.1" if host in {"0.0.0.0", "::"} else host
    try:
        with socket.create_connection((probe_host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _wait_for_retriever(
    settings: RetrieverSettings, process: Optional[subprocess.Popen]
) -> None:
    deadline = time.monotonic() + settings.startup_timeout
    while time.monotonic() < deadline:
        if _healthy(settings.health_url):
            return
        if process is not None and process.poll() is not None:
            raise RuntimeError(
                f"Local retriever exited during startup with code {process.returncode}."
            )
        time.sleep(1)
    raise TimeoutError(
        f"Retriever did not become healthy at {settings.health_url} within "
        f"{settings.startup_timeout:.0f}s."
    )


def _terminate(process: Optional[subprocess.Popen]) -> None:
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def _wait_for_services(
    env_process: subprocess.Popen,
    retriever_process: Optional[subprocess.Popen],
) -> int:
    if retriever_process is None:
        return env_process.wait()
    while True:
        env_code = env_process.poll()
        if env_code is not None:
            return env_code
        retriever_code = retriever_process.poll()
        if retriever_code is not None:
            _terminate(env_process)
            return retriever_code if retriever_code != 0 else 1
        time.sleep(0.5)


def run(env_port: int, env_host: str = "127.0.0.1") -> int:
    project_root = Path(__file__).resolve().parents[3]
    settings = RetrieverSettings.from_env(project_root)
    retriever_process: Optional[subprocess.Popen] = None
    env_process: Optional[subprocess.Popen] = None

    def stop_children(_signum=None, _frame=None):
        _terminate(env_process)
        _terminate(retriever_process)

    signal.signal(signal.SIGTERM, stop_children)
    signal.signal(signal.SIGINT, stop_children)
    try:
        already_healthy = _healthy(settings.health_url)
        if settings.managed:
            if already_healthy or _port_open(settings.host, settings.port):
                raise RuntimeError(
                    f"Managed Multi-Hop Reasoning retriever port {settings.host}:{settings.port} "
                    "is already in use. Stop the stale service or choose another "
                    "retriever_port."
                )
            missing = [
                path
                for path in (
                    settings.index_path,
                    settings.corpus_path,
                    settings.model_path,
                )
                if not path.exists()
            ]
            if missing:
                joined = ", ".join(str(path) for path in missing)
                raise FileNotFoundError(
                    "Local Multi-Hop Reasoning retriever assets are missing: "
                    f"{joined}. Run scripts/download_multi_hop_reasoning_retriever.py first."
                )
            retriever_process = subprocess.Popen(settings.command(sys.executable))
        elif not already_healthy:
            raise RuntimeError(
                "MULTI_HOP_REASONING_RETRIEVER_MANAGED=false, but the configured retriever "
                f"is not healthy at {settings.health_url}."
            )
        _wait_for_retriever(settings, retriever_process)

        env_process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "env_service.env_service",
                "--env",
                "multi_hop_reasoning",
                "--portal",
                env_host,
                "--port",
                str(env_port),
            ]
        )
        return _wait_for_services(env_process, retriever_process)
    finally:
        _terminate(env_process)
        # Only a retriever started by this launcher is owned and stopped here.
        _terminate(retriever_process)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-port", type=int, default=9003)
    parser.add_argument("--env-host", default="127.0.0.1")
    args = parser.parse_args(argv)
    raise SystemExit(run(args.env_port, args.env_host))


if __name__ == "__main__":
    main()
