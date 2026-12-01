"""Exercise a running Multi-Hop Reasoning EnvService and its real retriever end to end."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import uuid

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from env_service.env_client import EnvClient


def run_smoke(
    client,
    *,
    dataset: str,
    split: str,
    dataset_root: str,
    retriever_host: str,
    retriever_port: int,
    query: str,
    answer: str,
) -> dict:
    params = {
        "dataset_root": dataset_root,
        "dataset": dataset,
        "split": split,
        "max_assistant_turns": 5,
        "retriever_host": retriever_host,
        "retriever_port": retriever_port,
    }
    task_ids = client.get_env_profile(
        "multi_hop_reasoning", split=split, params=params, max_retry=1
    )
    if not task_ids:
        raise RuntimeError(f"Multi-Hop Reasoning returned no tasks for {dataset}/{split}")

    task_id = task_ids[0]
    instance_id = f"multi-hop-reasoning-smoke-{uuid.uuid4().hex[:12]}"
    released = False
    try:
        created = client.create_instance(
            "multi_hop_reasoning",
            task_id,
            instance_id=instance_id,
            params=params,
            max_retry=1,
            raise_on_failure=True,
        )
        instance_id = created.get("info", {}).get("instance_id") or instance_id
        search = client.step(
            instance_id,
            {
                "role": "assistant",
                "content": (
                    '<tool_call>{"name":"search","arguments":{"query":'
                    f"{json.dumps(query)}"
                    "}}</tool_call>"
                ),
            },
            max_retry=1,
            raise_on_failure=True,
        )
        if search.get("is_terminated"):
            raise RuntimeError("Search action terminated the episode unexpectedly")
        final = client.step(
            instance_id,
            {"role": "assistant", "content": f"<answer>{answer}</answer>"},
            max_retry=1,
            raise_on_failure=True,
        )
        if not final.get("is_terminated"):
            raise RuntimeError("Final answer did not terminate the episode")
        score = client.evaluate(
            instance_id, max_retry=1, raise_on_failure=True
        )
    finally:
        released = client.release_instance(
            instance_id, max_retry=1, raise_on_failure=True
        )
    return {
        "task_id": task_id,
        "instance_id": instance_id,
        "score": score,
        "released": released,
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:12134")
    parser.add_argument("--dataset-root", default="data/multi_hop_reasoning")
    parser.add_argument("--dataset", default="2wikimultihopqa")
    parser.add_argument("--split", default="dev")
    parser.add_argument("--retriever-host", default="127.0.0.1")
    parser.add_argument("--retriever-port", type=int, default=8012)
    parser.add_argument("--query", default="Who is Ada Lovelace?")
    parser.add_argument("--answer", default="smoke test answer")
    parser.add_argument("--timeout", type=float, default=180.0)
    args = parser.parse_args(argv)

    client = EnvClient(args.base_url)
    client.timeout = args.timeout
    response = client.session.get(f"{client.base_url}/healthz", timeout=10)
    response.raise_for_status()
    retriever_health_url = (
        f"http://{args.retriever_host}:{args.retriever_port}/health"
    )
    response = client.session.get(retriever_health_url, timeout=10)
    response.raise_for_status()
    result = run_smoke(
        client,
        dataset=args.dataset,
        split=args.split,
        dataset_root=args.dataset_root,
        retriever_host=args.retriever_host,
        retriever_port=args.retriever_port,
        query=args.query,
        answer=args.answer,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("MULTI_HOP_REASONING_SERVICE_SMOKE_OK")


if __name__ == "__main__":
    main()
