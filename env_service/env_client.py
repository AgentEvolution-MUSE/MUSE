# env_client.py

from typing import Dict, List, Any, Optional, Callable
import requests
import time
import random
import os
from datetime import datetime

from pathlib import Path

_OUTPUT_ROOT = Path(os.environ.get('MUSE_OUTPUT_ROOT', Path(__file__).resolve().parents[1] / 'outputs')).expanduser()
if not _OUTPUT_ROOT.is_absolute():
    _OUTPUT_ROOT = Path(__file__).resolve().parents[1] / _OUTPUT_ROOT
LOG_PATH = os.environ.get('CLIENT_LOG_PATH', str(_OUTPUT_ROOT / 'logs' / 'env_client.log'))

def safe_log(msg: str):
    try:
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]}] {msg}\n")
            f.flush()
            os.fsync(f.fileno())
    except Exception:
        pass  # Prevent logging failures from affecting the main RL process

def retry_call(
    fn: Callable,
    max_retry: int = 3,
    min_backoff: float = 3.0,
    max_backoff: float = 10.0,
    fail_return: Any = None,
    err_prefix: str = "",
    instance_id: str = "",
    action_name: str = "",
    raise_on_failure: bool = False,
):
    last_exception = None
    for i in range(max_retry):
        try:
            res = fn()
            if i>0:
                safe_log(f"{err_prefix} {action_name} [instance={instance_id}] succeed at try {i+1}/{max_retry}")
            return res
        except Exception as e:
            last_exception = e
            safe_log(f"{err_prefix} {action_name} [instance={instance_id}] retry {i+1}/{max_retry} failed: {e}")
            if i + 1 == max_retry:
                safe_log(f"{err_prefix} {action_name} [instance={instance_id}] max retries exceeded, fallback used.")
                if raise_on_failure and last_exception is not None:
                    raise last_exception
                return fail_return
            wait = random.uniform(min_backoff, max_backoff)
            time.sleep(wait)
    return fail_return

class EnvClient:
    def __init__(self, base_url: str = "http://localhost:8000", *, default_params=None):
        self.default_params = dict(default_params or {})
        self.base_url = base_url.rstrip("/")
        self.timeout = 150.0+random.uniform(50, 200)
        self.session = requests.Session()
        self.session.trust_env = False

    def _make_request(
        self,
        endpoint: str,
        env_type: str = "default",
        task_id: str = None,
        instance_id: str = None,
        messages: Dict[str, Any] = None,
        params: Dict[str, Any] = None,
    ) -> Dict:
        url = f"{self.base_url}/{endpoint.lstrip('/')}"
        data = {
            "env_type": env_type,
            "task_id": task_id,
            "instance_id": instance_id,
            "messages": messages or {},
            "params": {**self.default_params, **(params or {})},
        }
        try:
            # response = requests.post(url, json=data, timeout=self.timeout)
            response = self.session.post(
                url,
                json=data,
                timeout=self.timeout
            )
            response.raise_for_status()
            return response.json()
        except Exception as e:
            safe_log(
                f"[{endpoint}] _make_request failed (instance={instance_id}): {e}, data: {data}"
            )
            raise Exception(
                f"Request failed: {str(e)}, data: {data}"
            )

    def get_env_profile(
        self,
        env_type: str,
        split: str = "train",
        params: Optional[dict] = None,
        max_retry: int = 3
    ) -> List[str]:
        def call():
            response = self._make_request(
                endpoint="/get_env_profile",
                env_type=env_type,
                params={"split": split, **(params or {})},
            )
            if "data" in response:
                return response["data"]
            elif "task_ids" in response:
                return response["task_ids"]
            else:
                return []
        return retry_call(
            call,
            max_retry=max_retry,
            fail_return=[],
            err_prefix="[get_env_profile]",
            action_name="get_env_profile"
        )

    def get_tools_info(
        self, instance_id: str, messages: Dict = {}, params: Dict = {}, max_retry: int = 3
    ) -> Any:
        def call():
            response = self._make_request(
                endpoint="get_info",
                instance_id=instance_id,
                messages=messages,
                params=params,
            )
            return response.get("data", None)
        return retry_call(
            call,
            max_retry=max_retry,
            fail_return=None,
            err_prefix=f"[get_tools_info]",
            instance_id=instance_id,
            action_name="get_tools_info"
        )

    def create_instance(
        self,
        env_type: str,
        task_id: str,
        instance_id: Optional[str] = None,
        params: Optional[Dict] = None,
        max_retry: int = 3,
        raise_on_failure: bool = False,
    ) -> dict:
        fallback = {
            "state": [{"role": "system", "content": "create query failed, this is a empty task."},
                {"role": "user", "content": "create failed, this is a empty task,please close this task."}],
            "reward": 0,
            "is_terminated": False,
            "info": {"instance_id": instance_id or "", "task_id": task_id or ""},
        }
        def call():
            r = self._make_request(
                endpoint="create",
                env_type=env_type,
                task_id=task_id,
                instance_id=instance_id,
                params=params,
            )
            return r["data"]
        return retry_call(
            call,
            max_retry=max_retry,
            fail_return=fallback,
            err_prefix=f"[create_instance]",
            instance_id=instance_id,
            action_name="create_instance",
            raise_on_failure=raise_on_failure,
        )

    def step(
        self,
        instance_id: str,
        action: Dict = {},
        params: Dict = {},
        max_retry: int = 3,
        raise_on_failure: bool = False,
    ) -> dict:
        fallback = {
            "state": [{"role": "assistant", "content": "Step failed (timeout or exception),please retry"}],
            "reward": 0,
            "is_terminated": False,
            "info": {"instance_id": instance_id or "", "task_id": ""},
            "error": "EnvClient Fallback: Step failed due to timeout or server error",
        }
        def call():
            resp = self._make_request(
                endpoint="step",
                instance_id=instance_id,
                messages=action,
                params=params
            )
            return resp["data"]
        return retry_call(
            call,
            max_retry=max_retry,
            fail_return=fallback,
            err_prefix=f"[step]",
            instance_id=instance_id,
            action_name="step",
            raise_on_failure=raise_on_failure,
        )

    def evaluate(
        self,
        instance_id: str,
        messages: Dict = {},
        params: Dict = {},
        max_retry: int = 3,
        raise_on_failure: bool = False,
    ) -> float:
        def call():
            resp = self._make_request(
                endpoint="evaluate",
                instance_id=instance_id,
                messages=messages,
                params=params,
            )
            return resp.get("data", 0.0)
        return retry_call(
            call,
            max_retry=max_retry,
            fail_return=0.0,
            err_prefix=f"[evaluate]",
            instance_id=instance_id,
            action_name="evaluate",
            raise_on_failure=raise_on_failure,
        )

    def release_instance(
        self,
        instance_id: str,
        max_retry: int = 3,
        raise_on_failure: bool = False,
    ) -> bool:
        def call():
            resp = self._make_request(endpoint="release", instance_id=instance_id)
            return resp.get("success", False)
        return retry_call(
            call,
            max_retry=max_retry,
            fail_return=False,
            err_prefix=f"[release_instance]",
            instance_id=instance_id,
            action_name="release_instance",
            raise_on_failure=raise_on_failure,
        )


class LeakagePreventedEnvClient(EnvClient):
    def __init__(self, base_url: str = "http://localhost:8000", *, default_params=None):
        super().__init__(base_url, default_params=default_params)
        # Introduce a Session to manage the connection pool
        self.session = requests.Session()
        self.session.trust_env = False
        self.timeout = 30
        # Disable silent retry accumulation in requests; retry_call handles retries
        adapter = requests.adapters.HTTPAdapter(
            pool_connections=100,
            pool_maxsize=100,
            max_retries=0  # Set to 0 so application-level retry_call centrally manages retries
        )
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)

    def _make_request(
        self,
        endpoint: str,
        env_type: str = "default",
        task_id: str = None,
        instance_id: str = None,
        messages: Dict[str, Any] = None,
        params: Dict[str, Any] = None,
        custom_timeout: float = None,
    ) -> Dict:
        """
        Improved request method: employ a session and ensure connection-release signals arrive.
        """
        url = f"{self.base_url}/{endpoint.lstrip('/')}"
        data = {
            "env_type": env_type,
            "task_id": task_id,
            "instance_id": instance_id,
            "messages": messages or {},
            "params": {**self.default_params, **(params or {})},
        }
        actual_timeout = custom_timeout if custom_timeout is not None else self.timeout

        try:
            # Call self.session instead of requests directly
            # An explicit Connection: close header notifies the server sooner to release connections during resets
            # headers = {"Connection": "keep-alive"}
            headers = {"Connection": "close"} if endpoint == "release" else {"Connection": "keep-alive"}

            response = self.session.post(
                url,
                json=data,
                timeout=actual_timeout,
                headers=headers
            )
            response.raise_for_status()
            return response.json()

        except Exception as e:
            # Log detailed context for debugging AppWorld-side hangs
            # safe_log(f"[{endpoint}] Request failed. Instance: {instance_id}, Error: {str(e)}")
            safe_log(
                f"[{endpoint}] _make_request failed (instance={instance_id}): {e}, data: {data}"
            )
            raise Exception(f"LeakagePrevented Request failed: {str(e)}")

    def create_instance(
        self,
        env_type: str,
        task_id: str,
        instance_id: Optional[str] = None,
        params: Optional[Dict] = None,
        max_retry: int = 3,
        raise_on_failure: bool = False,
    ) -> dict:
        fallback = {
            "state": [{"role": "system", "content": "create query failed, this is a empty task."},
                {"role": "user", "content": "create failed, this is a empty task,please close this task."}],
            "reward": 0,
            "is_terminated": False,
            "info": {"instance_id": instance_id or "", "task_id": task_id or ""},
        }
        def call():
            r = self._make_request(
                endpoint="create",
                env_type=env_type,
                task_id=task_id,
                instance_id=instance_id,
                params=params,
                custom_timeout=60.0
            )
            return r["data"]
        return retry_call(
            call,
            max_retry=max_retry,
            fail_return=fallback,
            err_prefix=f"[create_instance]",
            instance_id=instance_id,
            action_name="create_instance",
            raise_on_failure=raise_on_failure,
        )

    def close(self):
        """
        Fully close the connection pool.
        Run when MUSEEngine calls _flush_memory.
        """
        try:
            self.session.close()
        except Exception as e:
            pass # Avoid errors during destruction



# Usage example
def main():
    client = EnvClient()
    env_type = "appworld"

    # Retrieve the task list
    task_ids = client.get_env_profile(env_type)
    print(f"Available tasks: {task_ids}")

    # Create an instance
    task_id = task_ids[0] if task_ids else None
    if not task_id:
        print("The task list is empty; cannot create an instance!")
        return
    init_response = client.create_instance(env_type, task_id)
    print("init state", init_response)
    instance_id = init_response["info"]["instance_id"]
    query = init_response.get("state", [])
    print(f"Created instance {instance_id} with query: {query}")

    # Execute an action
    action = {"role": "assistant", "content": "print('hello appworld!!')"}
    result = client.step(instance_id, action)
    print(f"Step result: {result}")

    # Evaluate
    score = client.evaluate(instance_id)
    print(f"Evaluation score: {score}")

    # Release the instance
    success = client.release_instance(instance_id)
    print(f"Instance released: {success}")


if __name__ == "__main__":
    main()
