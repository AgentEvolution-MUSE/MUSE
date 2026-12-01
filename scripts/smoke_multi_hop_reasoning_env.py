"""Run a local Multi-Hop Reasoning lifecycle smoke test without a retriever service."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from env_service.environments.multi_hop_reasoning.dataset_loader import MultiHopReasoningDataset
from env_service.environments.multi_hop_reasoning.retrieval_client import Passage
from env_service.environments.multi_hop_reasoning.multi_hop_reasoning_env import MultiHopReasoningEnv


class FixtureRetriever:
    def search(self, queries):
        return [[Passage("Smoke document", "Synthetic retrieval response.")] for _ in queries]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", default="data/multi_hop_reasoning")
    parser.add_argument("--dataset", default="2wikimultihopqa")
    parser.add_argument("--split", default="dev")
    parser.add_argument("--count", type=int, default=64)
    args = parser.parse_args()

    params = {
        "dataset_root": args.dataset_root,
        "dataset": args.dataset,
        "split": args.split,
        "max_assistant_turns": 5,
    }
    dataset = MultiHopReasoningDataset(args.dataset_root, args.dataset, args.split)
    task_ids = dataset.task_ids()[: args.count]
    for index, task_id in enumerate(task_ids):
        env = MultiHopReasoningEnv(task_id, f"smoke-{index}", params, FixtureRetriever())
        initial = env.get_init_state()
        assert [message["role"] for message in initial["state"]] == ["system", "user"]
        search = env.step({
            "role": "assistant",
            "content": '<tool_call>{"name":"search","arguments":{"query":"smoke query"}}</tool_call>',
        })
        assert search["state"][0]["role"] == "user" and not search["is_terminated"]
        answer = env.record.answers[0] if env.record.answers else "unknown"
        final = env.step({"role": "assistant", "content": f"<answer>{answer}</answer>"})
        assert final["state"][0]["role"] == "user" and final["is_terminated"]
        if env.record.answers:
            assert env.evaluate() == 1.0
        env.close()
    print(json.dumps({"dataset": args.dataset, "split": args.split, "episodes": len(task_ids), "status": "ok"}))


if __name__ == "__main__":
    main()
