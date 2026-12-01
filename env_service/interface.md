# Environment Service API Reference

The environment service exposes task discovery, instance creation, interaction,
evaluation, and cleanup. The release supplies the APPWorld adapter. The HTTP
implementation is in [env_service.py](env_service.py), and the synchronous
Python client is in [env_client.py](env_client.py).

## Address and Request Format

`EnvClient` defaults to `http://localhost:8000`. MUSE launches the service on
the port specified by `env.port` in the selected experiment profile. Pass that
address explicitly when connecting from a separate client.

The six environment operations accept JSON through `POST`. The health check
accepts `GET /healthz` and returns HTTP 200 with the text `OK`.

The shared request schema contains:

| Field | Type | Meaning |
| --- | --- | --- |
| `env_type` | string or null | Registered adapter name. The service default is `appworld`. |
| `task_id` | string or null | Task identifier for instance creation. |
| `instance_id` | string or null | Identifier for an existing instance or an optional creation identifier. |
| `messages` | object | Action or operation-specific message. Defaults to `{}`. |
| `params` | object | Operation-specific options. Defaults to `{}`. |

Successful operation responses contain `success` and `data`. The client
returns the `data` payload for task discovery, creation, interaction,
evaluation, and tool information. Instance release returns the `success`
value. The health check has a plain-text response.

## Operations

| Endpoint | Request fields | Response payload | Python client method |
| --- | --- | --- | --- |
| `POST /get_env_profile` | `env_type`, optional `params.split` | Task ID list in `data`. Split defaults to `train`. | `get_env_profile(env_type, split="train", params=None)` |
| `POST /create` | `env_type`, `task_id`, optional `instance_id` and `params` | Initial state dictionary in `data`. | `create_instance(env_type, task_id, instance_id=None, params=None)` |
| `POST /get_info` | `instance_id`, optional `messages` and `params` | Adapter-specific tool information in `data`. | `get_tools_info(instance_id, messages={}, params={})` |
| `POST /step` | `instance_id`, action in `messages`, optional `params` | Updated state dictionary in `data`. | `step(instance_id, action={}, params={})` |
| `POST /evaluate` | `instance_id`, optional `messages` and `params` | Evaluation score in `data`. | `evaluate(instance_id, messages={}, params={})` |
| `POST /release` | `instance_id` | Release status in `success`, with `data: null`. | `release_instance(instance_id)` |

The client accepts an `action` argument for `step` and serializes it into the
HTTP field `messages`. State dictionaries contain `state`, `reward`,
`is_terminated`, and `info`. Instance and task identifiers are recorded under
`info`. The adapter determines the message contents and reward semantics.

For the paper experiments, oracle outcomes come from APPWorld task evaluation.
Synthetic-task outcomes are assessed by the MUSE supervision pipeline against
the generated query and validated reference. Preserve the task source when
recording rewards for training and analysis.

## Python Workflow

Run this example from the repository root after starting the environment
service. Replace the address with the port from the selected profile.

```python
from env_service.env_client import EnvClient

client = EnvClient(base_url="http://localhost:8099")
task_ids = client.get_env_profile("appworld", split="train")
if not task_ids:
    raise RuntimeError("Task discovery returned no tasks. Inspect the client log.")

initial = client.create_instance(
    "appworld", task_ids[0], raise_on_failure=True
)
instance_id = initial["info"]["instance_id"]
try:
    print(initial["state"])
    print(client.get_tools_info(instance_id))
    result = client.step(
        instance_id,
        {"role": "assistant", "content": "print('hello world')"},
        raise_on_failure=True,
    )
    print(result)
    print(client.evaluate(instance_id, raise_on_failure=True))
finally:
    client.release_instance(instance_id, raise_on_failure=True)
```

The sample action exercises the interaction interface. A task-solving agent
constructs actions from the task query, available APIs, and current state.
Stop submitting actions after `is_terminated` becomes `True`, and release the
instance when execution finishes.

## Direct HTTP Requests

```bash
curl http://localhost:8099/healthz

curl -X POST http://localhost:8099/get_env_profile \
  -H "Content-Type: application/json" \
  -d '{"env_type":"appworld","params":{"split":"train"}}'

curl -X POST http://localhost:8099/step \
  -H "Content-Type: application/json" \
  -d '{"instance_id":"your-instance-id","messages":{"role":"assistant","content":"print(1)"}}'

curl -X POST http://localhost:8099/release \
  -H "Content-Type: application/json" \
  -d '{"instance_id":"your-instance-id"}'
```

## Timeouts, Retries, and Errors

Each `EnvClient` instance samples a request timeout from 200 to 350 seconds.
Client methods default to three total attempts, with a random delay from
3 to 10 seconds between failed attempts. These retries belong to the Python
client. Direct HTTP callers configure their own retry policy.

After exhausted attempts, the default client returns an empty task list,
`None` for tool information, a fallback state for creation or interaction,
`0.0` for evaluation, or `False` for release. Creation, interaction,
evaluation, and release accept `raise_on_failure=True` to raise the final
exception instead. Inspect failures before interpreting a fallback reward
as task performance.

Client logs default to `${MUSE_OUTPUT_ROOT}/logs/env_client.log`, with
`MUSE_OUTPUT_ROOT` defaulting to `<repository>/outputs`. `CLIENT_LOG_PATH`
overrides the log file. The service returns HTTP errors for invalid requests
and execution failures. See the [rollout guide](../docs/guidelines/rollout_and_environment.md)
for orchestration, concurrency, and service recovery.
