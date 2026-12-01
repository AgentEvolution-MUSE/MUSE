import os
import getpass
import time
import subprocess
import requests
import gc
import ray
import signal
import shlex
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Any, List, Optional
from loguru import logger
import threading
import psutil

from env_service.env_client import LeakagePreventedEnvClient
from muse.paths import REPO_ROOT, resolve_config_paths, environment_launch_command

class MUSEEnvironmentManager:
    def __init__(self, config: Dict):
        self.config = resolve_config_paths(config)
        self.logger = logger

        self.env_type = self.config.get("env", {}).get('type', 'appworld')
        self.server_ip = self.config.get("env", {}).get("server_ip", "localhost")
        self.server_port = self.config.get("env", {}).get("port", 8080)
        default_script = str(REPO_ROOT / 'env_service/launch_script' / f'{self.env_type}.sh')
        self.launch_script = self.config.get('env', {}).get('launch_script', default_script)
        self.launch_cmd = environment_launch_command(self.config)

        self.env_max_workers = self.config.get("env", {}).get('max_workers', 16)
        self.startup_timeout = float(
            self.config.get("env", {}).get("startup_timeout", 300)
        )

        # [Core] Transparent restart counter.
        self.restart_threshold = self.config.get('env', {}).get('restart_threshold', 400)
        self.total_released_count = 0
        self.force_restart = False
        self.count_lock = threading.Lock()
        # A restart rebuilds the shared client and thread pool.  Serialize it so
        # phase-boundary cleanup and an emergency scheduler restart cannot race.
        self.restart_lock = threading.RLock()
        self.allow_mid_rollout_threshold_restart = False
        self.current_rollout_size = 0
        self.current_rollout_phase = None


        # ================== Memory monitoring module ==================
        self.memory_danger = False
        self.memory_recovery_failed = False
        self.last_memory_snapshot = None
        self.memory_threshold = float(
            self.config.get("env", {}).get("memory_threshold", 95.0)
        )
        if not 0.0 < self.memory_threshold <= 100.0:
            raise ValueError("env.memory_threshold must be in (0, 100]")
        self._memory_monitor_stop = threading.Event()
        self.mem_monitor_thread = threading.Thread(target=self._memory_monitor_loop, daemon=True)
        # ===========================================================


        self.server_process = None
        self.server_process_group = None
        self.env_client: Optional[LeakagePreventedEnvClient] = None
        self.thread_pool: Optional[ThreadPoolExecutor] = None
        # Published lifecycle epoch for consumers that retain adapters around
        # ``env_client``.  Advance it only after the replacement client passes
        # its health check, so readers never bind to a half-built generation.
        self.resource_generation = 0

        # Initialize the environment and thread pool immediately on instantiation.
        if not self.reinit_resources(restart_server=True):
            raise RuntimeError(
                f"{self.env_type} environment server failed to start on "
                f"{self.server_ip}:{self.server_port}"
            )
        self.mem_monitor_thread.start()

    def _memory_monitor_loop(self):
        """Silently monitor physical system memory in the background every 5 seconds."""
        self.logger.info(f"🛡️ [Memory Monitor] Active. Danger threshold set to {self.memory_threshold}%")
        while not self._memory_monitor_stop.is_set():
            try:
                self._check_memory_pressure()
            except Exception as exc:
                self.logger.debug(f"[Memory Monitor] Inspection failed: {exc}")
            self._memory_monitor_stop.wait(5)

    def _check_memory_pressure(self) -> None:
        """Inspect this job once when system RAM first crosses the guard."""
        mem_percent = float(psutil.virtual_memory().percent)
        if mem_percent < self.memory_threshold:
            return
        with self.count_lock:
            if self.memory_danger:
                return
        snapshot = self._inspect_current_task_memory("threshold")
        with self.count_lock:
            if self.memory_danger:
                return
            self.last_memory_snapshot = snapshot
            self.memory_danger = True
        self.logger.critical(
            f"🚨 [OOM PREVENTION] System RAM hit {mem_percent:.1f}% "
            f"(threshold={self.memory_threshold:.1f}%). Current task RSS="
            f"{snapshot['task_rss_gb']:.2f} GB; owned env server RSS="
            f"{snapshot['env_server_rss_gb']:.2f} GB. Triggering safe drain and restart."
        )

    def _iter_owned_env_processes(self):
        """Return processes attributable to this manager's env server only."""
        username = getpass.getuser()
        ray_uid = f"ray_{self.env_type}_{username}_{self.server_port}"
        env_tmp = os.path.abspath(f"/tmp/{ray_uid}")
        main_pid = os.getpid()
        owned = []
        for proc in psutil.process_iter(['pid', 'cmdline', 'username']):
            try:
                if proc.info['pid'] == main_pid or proc.info['username'] != username:
                    continue
                cmdline_parts = proc.info['cmdline'] or []
                cmdline = " ".join(cmdline_parts)
                is_target = ray_uid in cmdline or (
                    any("env_service" in part for part in cmdline_parts)
                    and str(self.server_port) in cmdline_parts
                )
                if not is_target:
                    try:
                        env = proc.environ()
                        is_target = (
                            env.get("RAY_TMPDIR") == env_tmp
                            or env.get("RAY_RUNTIME_ENV_TEMPORARY_REFERENCE_DIR") == env_tmp
                        )
                    except (psutil.AccessDenied, psutil.NoSuchProcess):
                        pass
                if is_target:
                    owned.append(proc)
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue
        return owned

    @staticmethod
    def _rss_bytes(processes) -> int:
        rss = 0
        seen = set()
        for proc in processes:
            try:
                if proc.pid in seen:
                    continue
                seen.add(proc.pid)
                rss += proc.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue
        return rss

    def _inspect_current_task_memory(self, stage: str) -> Dict[str, Any]:
        """Attribute system pressure to this Python tree and owned env server."""
        mem_info = psutil.virtual_memory()
        try:
            root = psutil.Process(os.getpid())
            task_processes = [root, *root.children(recursive=True)]
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            task_processes = []
        env_processes = self._iter_owned_env_processes()
        gib = float(1024 ** 3)
        snapshot = {
            "stage": stage,
            "system_percent": float(mem_info.percent),
            "system_used_gb": (mem_info.total - mem_info.available) / gib,
            "system_total_gb": mem_info.total / gib,
            "task_rss_gb": self._rss_bytes(task_processes) / gib,
            "task_process_count": len({proc.pid for proc in task_processes}),
            "env_server_rss_gb": self._rss_bytes(env_processes) / gib,
            "env_server_process_count": len({proc.pid for proc in env_processes}),
        }
        self.logger.warning(
            f"📊 [Memory Attribution:{stage}] system="
            f"{snapshot['system_used_gb']:.2f}/{snapshot['system_total_gb']:.2f} GB "
            f"({snapshot['system_percent']:.1f}%); task_tree="
            f"{snapshot['task_rss_gb']:.2f} GB/{snapshot['task_process_count']} proc; "
            f"owned_env={snapshot['env_server_rss_gb']:.2f} GB/"
            f"{snapshot['env_server_process_count']} proc."
        )
        return snapshot


    def _restart_env_server(self) -> bool:
        """Precisely kill this instance's Ray processes and descendants to prevent orphan processes from escaping."""
        self.logger.warning(f"💣 [EnvManager] Precision Killing Env Server (Port: {self.server_port})...")

        username = getpass.getuser()
        # ray_uid = f"ray_appworld_{username}_{self.server_port}"
        ray_uid = f"ray_{self.env_type}_{username}_{self.server_port}"
        env_tmp = os.path.abspath(f"/tmp/{ray_uid}")

        main_pid = os.getpid()
        killed_count = 0

        # =====================================================================
        # Phase 1: clean up by process tree and environment variables before lsof to avoid creating orphans.
        # =====================================================================
        for proc in psutil.process_iter(['pid', 'cmdline', 'username']):
            try:
                # Always exclude the main process.
                if proc.info['pid'] == main_pid:
                    continue

                if proc.info['username'] == username:
                    cmdline_parts = proc.info['cmdline'] or []
                    cmdline = " ".join(cmdline_parts)
                    is_target = False

                    # Criterion 1: matching command-line signature (for the main service).
                    if ray_uid in cmdline or (
                        any("env_service" in part for part in cmdline_parts)
                        and str(self.server_port) in cmdline_parts
                    ):
                        is_target = True
                    else:
                        # Criterion 2: matching environment-variable signature.
                        # (This identifies hidden orphan processes such as ray::RemoteEnv and appworld.)
                        try:
                            env = proc.environ()
                            if env.get("RAY_TMPDIR") == env_tmp or env.get("RAY_RUNTIME_ENV_TEMPORARY_REFERENCE_DIR") == env_tmp:
                                is_target = True
                        except Exception:
                            pass

                    if is_target:
                        # Kill descendants first.
                        for child in proc.children(recursive=True):
                            try:
                                if child.pid == main_pid: continue
                                child.kill()
                                killed_count += 1
                            except (psutil.NoSuchProcess, psutil.AccessDenied): pass

                        # Then kill the process itself.
                        try:
                            proc.kill()
                            killed_count += 1
                        except: pass
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue

        if killed_count > 0:
            self.logger.info(f"🎯 [Precision Kill] Python Process Tree & Environ eliminated {killed_count} processes tied to Port {self.server_port}.")

        # =====================================================================
        # Phase 2: final fallback cleanup based only on listening ports.
        # =====================================================================
        kill_port_cmd = f"lsof -t -i:{self.server_port} -sTCP:LISTEN | xargs -r kill -9"
        subprocess.run(kill_port_cmd, shell=True, stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL)

        time.sleep(5)

        # =====================================================================
        # Memory check: confirm reclaimed memory has returned to the system.
        # =====================================================================
        try:
            mem_info = psutil.virtual_memory()
            used_gb = (mem_info.total - mem_info.available) / (1024 ** 3)
            total_gb = mem_info.total / (1024 ** 3)
            self.logger.info(f"📊 [Memory Check] Post-Kill RAM usage: {used_gb:.2f} GB / {total_gb:.2f} GB ({mem_info.percent}% used).")
            if mem_info.percent > 50.0:
                self.logger.warning(f"⚠️ [Memory Check] RAM usage is still unusually high. Check for other jobs on this node.")
        except Exception as e:
            self.logger.warning(f"Could not fetch memory stats: {e}")

        # 2. Start the service (conda run recommended).
        self.logger.info(f"🚀 [EnvManager] Launching Env Server: {self.launch_cmd}")
        # Change 4: dynamic log filenames.
        boot_log_file = f"./DebugLogs/{self.env_type}_boot_{self.server_port}.log"
        os.makedirs("./DebugLogs", exist_ok=True)

        username = getpass.getuser()
        os.makedirs(env_tmp, exist_ok=True)

        env_for_subprocess = os.environ.copy()
        env_for_subprocess["RAY_TMPDIR"] = env_tmp
        env_for_subprocess["RAY_RUNTIME_ENV_TEMPORARY_REFERENCE_DIR"] = env_tmp
        # =====================================================================
        # Change 5: inject user-supplied environment variables from YAML.
        # =====================================================================
        custom_envs = self.config.get("env", {}).get("custom_envs", {})
        for k, v in custom_envs.items():
            env_for_subprocess[k] = str(v)

        f_log = None
        try:
            check_env = subprocess.run("which conda && conda --version", shell=True, capture_output=True, text=True, executable="/bin/bash")
            self.logger.info(f"🔍 [EnvManager] Shell check: {check_env.stdout.strip() if check_env.returncode==0 else 'Conda NOT found'}")
            f_log = open(boot_log_file, "w")
            self.server_process = subprocess.Popen(
                self.launch_cmd,
                shell=True,
                executable="/bin/bash",
                start_new_session=True,
                # stdout=subprocess.DEVNULL,
                # stderr=subprocess.DEVNULL,
                env=env_for_subprocess,
                stdout=f_log,
                stderr=subprocess.STDOUT, # Write errors to the same file.
                bufsize=1,
                close_fds=True
            )
            self.server_process_group = os.getpgid(self.server_process.pid)
        except Exception as e:
            if f_log is not None:
                f_log.close()
            self.logger.error(f"Failed to spawn subprocess: {e}")
            return False

        # 3. Poll health checks.
        max_wait = self.startup_timeout
        url = f"http://{self.server_ip}:{self.server_port}/get_env_profile"
        check_data = {
            "env_type": self.env_type,
            "task_id": None,
            "instance_id": None,
            "messages": {},
            "params": {**self.config.get("env", {}).get("params", {}), "split": "train"}
        }
        check_session = requests.Session()
        check_session.trust_env = False

        start_time = time.time()
        try:
            while time.time() - start_time < max_wait:
                if self.server_process.poll() is not None:
                    exit_code = self.server_process.returncode
                    if f_log is not None:
                        f_log.close()
                        f_log = None
                    self.logger.error(
                        f"❌ [EnvManager] Env Server exited during startup "
                        f"with code {exit_code}."
                    )
                    self._terminate_server_process()
                    self._log_boot_tail(boot_log_file)
                    return False
                try:
                    resp = check_session.post(url, json=check_data, timeout=5)
                    if resp.status_code == 200:
                        if f_log is not None:
                            f_log.close()
                            f_log = None
                        self.logger.info(f"✅ [EnvManager] Env Server is ONLINE and Ready.")
                        return True
                    time.sleep(3)
                except requests.exceptions.ConnectionError:
                    time.sleep(3)
                except Exception as e:
                    self.logger.debug(f"Waiting for server... last status: {e}")
                    time.sleep(3)
            self._terminate_server_process()
            if f_log is not None:
                f_log.close()
                f_log = None
            self._log_boot_tail(boot_log_file)
            self.logger.error(
                f"❌ [EnvManager] Env Server failed to start within {max_wait}s."
            )
            return False
        finally:
            check_session.close()
            if f_log is not None:
                f_log.close()

    def _log_boot_tail(self, boot_log_file: str) -> None:
        """Log the useful end of the server boot log after a failed start."""
        if not os.path.exists(boot_log_file):
            return
        self.logger.error(f"📑 [EnvManager] Reading tail of {boot_log_file}:")
        with open(boot_log_file, "r", encoding="utf-8", errors="replace") as handle:
            for line in deque(handle, maxlen=80):
                self.logger.error(
                    f"[{self.env_type.upper()}-STDOUT] {line.strip()}"
                )

    def _terminate_server_process(self, grace_seconds: float = 5.0) -> None:
        """Terminate the complete process group owned by the env server."""
        process = getattr(self, "server_process", None)
        if process is None:
            return

        process_group = getattr(self, "server_process_group", None)
        if process_group is None:
            try:
                process_group = os.getpgid(process.pid)
            except ProcessLookupError:
                process.poll()
                self.server_process = None
                self.server_process_group = None
                return
        try:
            os.killpg(process_group, signal.SIGTERM)
        except ProcessLookupError:
            process.poll()
            self.server_process = None
            self.server_process_group = None
            return

        deadline = time.monotonic() + grace_seconds
        while time.monotonic() < deadline:
            process.poll()
            try:
                os.killpg(process_group, 0)
            except ProcessLookupError:
                self.server_process = None
                self.server_process_group = None
                return
            time.sleep(0.05)

        self.logger.warning(
            f"Env server process group {process_group} did not stop after "
            f"{grace_seconds:.1f}s; sending SIGKILL."
        )

        try:
            os.killpg(process_group, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=grace_seconds)
        except subprocess.TimeoutExpired:
            self.logger.error(
                f"Env server process group {process_group} survived SIGKILL."
            )
            return
        self.server_process = None
        self.server_process_group = None

    def close(self) -> None:
        """Release the client, worker pool, and owned env server process."""
        stop_event = getattr(self, "_memory_monitor_stop", None)
        if stop_event is not None:
            stop_event.set()
        self._discard_failed_resources(terminate_server=True)
        monitor = getattr(self, "mem_monitor_thread", None)
        if (
            monitor is not None
            and monitor is not threading.current_thread()
            and monitor.is_alive()
        ):
            monitor.join(timeout=1.0)

    def _discard_failed_resources(self, terminate_server: bool) -> None:
        """Best-effort cleanup for resources that were never published healthy."""
        client, self.env_client = getattr(self, "env_client", None), None
        pool, self.thread_pool = getattr(self, "thread_pool", None), None
        try:
            if client is not None:
                client.close()
        except Exception as exc:
            self.logger.warning(f"Failed to close unhealthy EnvClient: {exc}")
        try:
            if pool is not None:
                pool.shutdown(wait=False, cancel_futures=True)
        except Exception as exc:
            self.logger.warning(f"Failed to close unhealthy worker pool: {exc}")
        if terminate_server:
            self._terminate_server_process()

    def reinit_resources(self, restart_server: bool = False):
        """[Hard Reset] Rebuild the thread pool and environment client."""
        with self.restart_lock:
            return self._reinit_resources_locked(restart_server=restart_server)

    def _reinit_resources_locked(self, restart_server: bool = False):
        """Implementation of ``reinit_resources`` while ``restart_lock`` is held."""
        recovering_memory = restart_server and self.memory_danger
        # if ray.is_initialized():
        #     ray.shutdown()

        # 1. Terminate the old thread pool.
        if self.thread_pool is not None:
            self.thread_pool.shutdown(wait=True, cancel_futures=True)

        # 2. Terminate the old EnvClient (close the session).
        if self.env_client is not None:
            self.env_client.close()
            self.env_client = None

        gc.collect()

        if restart_server:
            if not self._restart_env_server():
                self.logger.error(
                    "❌ [EnvManager] Resource initialization aborted because "
                    "the Env Server did not become ready."
                )
                return False
        else:
            self.logger.info(f"🧹 [EnvManager] Cleaning up residual training actors only...")
            cmd = f"ps -ef | grep 'ray::' | grep -v '{self.server_port}' | awk '{{print $2}}' | xargs -r kill -9"
            subprocess.run(cmd, shell=True, stderr=subprocess.DEVNULL)

        time.sleep(2)



        # 3. Reinitialize.
        self.thread_pool = ThreadPoolExecutor(max_workers=self.env_max_workers)
        server_url =  f"http://{self.server_ip}:{self.server_port}/"
        self.env_client = LeakagePreventedEnvClient(
            base_url=server_url, default_params=self.config.get("env", {}).get("params", {})
        )

        max_wait = 120
        url = f"http://{self.server_ip}:{self.server_port}/get_env_profile"
        check_data = {
            "env_type": self.env_type,
            "task_id": None,
            "instance_id": None,
            "messages": {},
            "params": {**self.config.get("env", {}).get("params", {}), "split": "train"}
        }
        check_session = requests.Session()
        check_session.trust_env = False

        start_time = time.time()
        healthy = False
        try:
            while time.time() - start_time < max_wait:
                try:
                    resp = check_session.post(url, json=check_data, timeout=5)
                    if resp.status_code == 200:
                        self.logger.info(f"✅ [EnvManager] Env Client is ONLINE and Ready.")
                        if recovering_memory:
                            gc.collect()
                            snapshot = self._inspect_current_task_memory("post_restart")
                            self.last_memory_snapshot = snapshot
                            if snapshot["system_percent"] >= self.memory_threshold:
                                with self.count_lock:
                                    self.memory_danger = True
                                    self.memory_recovery_failed = True
                                self.logger.critical(
                                    f"❌ [Memory Recovery] RAM remains at "
                                    f"{snapshot['system_percent']:.1f}% after owned env "
                                    "restart; refusing to dispatch new rollout tasks."
                                )
                                return False
                        with self.count_lock:
                            self.memory_danger = False
                            self.memory_recovery_failed = False
                        self.resource_generation += 1
                        healthy = True
                        return True
                    time.sleep(3)
                except requests.exceptions.ConnectionError:
                    time.sleep(3)
                except Exception as e:
                    self.logger.debug(f"Waiting for server... last status: {e}")
                    return False
            self.logger.error(
                f"❌ [EnvManager] Env Client failed its health check within "
                f"{max_wait}s."
            )
            return False
        finally:
            check_session.close()
            if not healthy:
                self._discard_failed_resources(terminate_server=restart_server)

    def begin_rollout_phase(self, total_trajectories: int, phase_name: str) -> None:
        """Declare a logical rollout phase and its planned trajectory count.

        Routine threshold restarts are useful for very large phases, but are
        disruptive for normal training/evaluation phases.  Emergency restarts
        (memory danger or repeated init failure) remain available separately.
        """
        total_trajectories = max(0, int(total_trajectories))
        with self.count_lock:
            self.current_rollout_size = total_trajectories
            self.current_rollout_phase = phase_name
            self.allow_mid_rollout_threshold_restart = (
                total_trajectories > self.restart_threshold
            )
        self.logger.info(
            f"🧭 [EnvManager] Begin {phase_name}: {total_trajectories} trajectories; "
            f"mid-rollout threshold restart="
            f"{self.allow_mid_rollout_threshold_restart} "
            f"(threshold={self.restart_threshold})."
        )

    def restart_at_phase_boundary(self, phase_name: str) -> bool:
        """Restart once after a completed rollout phase and reset its counters."""
        self.logger.warning(
            f"🧹 [Phase Boundary] {phase_name} completed. Restarting Env Server once."
        )
        success = bool(self.reinit_resources(restart_server=True))
        with self.count_lock:
            self.allow_mid_rollout_threshold_restart = False
            self.current_rollout_size = 0
            self.current_rollout_phase = None
            # A boundary restart is one completed restart attempt.  Reset the
            # phase counters even when its health check fails, otherwise the
            # next phase immediately enters another threshold-restart loop.
            self.total_released_count = 0
            self.force_restart = False
            if success:
                self.memory_danger = False
        if not success:
            self.logger.error(
                f"❌ [Phase Boundary] Env restart after {phase_name} failed; "
                "phase counters were reset to avoid an immediate restart loop."
            )
        return success

    # ==========================================
    # Public core interfaces (transparent management).
    # ==========================================

    def get_env_profile(self, split: str) -> List[str]:
        return self.env_client.get_env_profile(self.env_type, split=split)

    def evaluate(self, instance_id: str, **kwargs) -> float:
        return self.env_client.evaluate(instance_id, **kwargs)

    # def submit_init(self, tid: str):
    #     """Submit asynchronously: initialize the environment and intercept transparent restarts."""
    #     # [Core logic] Perform a full cleanup before creating a new environment when the threshold is reached.
    #     if self.total_released_count >= self.restart_threshold:
    #         self.logger.info(f"♻️ [EnvManager] Threshold reached ({self.total_released_count}/{self.restart_threshold}). Triggering transparent restart before new batch...")
    #         self.reinit_resources(restart_server=True)
    #         self.total_released_count = 0  # Reset the counter.
    #         time.sleep(10)

    #     return self.thread_pool.submit(self._safe_init_env, tid)

    def batch_env_init(self, tids:List[int]):
        with self.count_lock:
            threshold_restart = (
                self.allow_mid_rollout_threshold_restart
                and self.total_released_count >= self.restart_threshold
            )
            needs_restart = (
                threshold_restart
                or self.memory_danger
                or self.force_restart
            )

        if needs_restart:
            reason = (
                "threshold" if threshold_restart
                else "memory danger" if self.memory_danger
                else "forced recovery"
            )
            self.logger.info(
                f"♻️ [EnvManager] {reason} restart requested "
                f"({self.total_released_count}/{self.restart_threshold}). "
                "Restarting before the next sync batch..."
            )
            success = bool(self.reinit_resources(restart_server=True))
            with self.count_lock:
                if success:
                    self.total_released_count = 0
                    self.force_restart = False
                    self.memory_danger = False
            if not success and self.memory_recovery_failed:
                snapshot = self.last_memory_snapshot or {}
                raise MemoryError(
                    "Memory recovery failed after restarting the owned env server: "
                    f"system RAM is {snapshot.get('system_percent', 'unknown')}% "
                    f"(threshold={self.memory_threshold}%)."
                )
            if not success:
                raise RuntimeError(
                    f"Environment server restart failed during {reason}; "
                    "rollout dispatch aborted."
                )
            time.sleep(5)

        futures = [self.thread_pool.submit(self._safe_init_env, tid) for tid in tids]

        return futures


    def submit_step(self, instance_id: str, action: Dict):
        """Submit asynchronously: execute an environment action."""
        return self.thread_pool.submit(self._safe_step_env, instance_id, action)

    def submit_evaluate(self, instance_id: str):
        """Submit evaluation to the existing environment worker pool."""
        return self.thread_pool.submit(self.evaluate, instance_id)

    def submit_release(self, instance_id: str):
        """Submit asynchronously: release an environment instance and update the transparent counter."""
        with self.count_lock:
            self.total_released_count += 1
        if instance_id:
            return self.thread_pool.submit(self.env_client.release_instance, instance_id)
        return None

    def record_async_release(self, instance_id: str) -> None:
        """Keep phase-boundary restart accounting for the async gateway."""
        if not instance_id:
            return
        with self.count_lock:
            self.total_released_count += 1

    # ==========================================
    # Safe execution wrappers (run in ThreadPool).
    # ==========================================

    def _safe_init_env(self, tid: str) -> Dict:
        try:
            res = self.env_client.create_instance(self.env_type, tid, params={"prompt": True})
            if "create failed" in str(res.get("state", "")):
                return {"instance_id": None, "state": [], "error": "EnvClient Fallback: Create failed due to timeout or server error"}

            return {
                "instance_id": res["info"]["instance_id"],
                "state": res["state"],
                "error": None
            }
        except Exception as e:
            self.logger.error(f"Init failed for task {tid}: {e}")
            return {"instance_id": None, "state": [], "error": str(e)}

    def _safe_step_env(self, instance_id: str, action: Dict) -> Dict:
        try:
            res = self.env_client.step(instance_id, action)
        except Exception as e:
            self.logger.error(f"Env step failed for {instance_id}: {e}")
            return {"state": [], "reward": 0.0, "is_terminated": True, "error": str(e)}
        if not isinstance(res, dict):
            return {
                "state": [],
                "reward": 0.0,
                "is_terminated": True,
                "error": f"EnvClient returned invalid step payload: {type(res).__name__}",
            }
        state = res.get("state")
        has_fallback_msg = isinstance(state, list) and any(
            isinstance(msg, dict)
            and str(msg.get("content", "")).startswith(
                "Step failed (timeout or exception)"
            )
            for msg in state
        )
        if res.get("error") or has_fallback_msg:
            normalized = dict(res)
            normalized["error"] = str(
                res.get("error")
                or "EnvClient Fallback: Step failed due to timeout or server error"
            )
            normalized["is_terminated"] = True
            return normalized
        return res
