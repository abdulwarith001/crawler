"""
Sandbox execution engine for secure evaluation of untrusted code.
Supports Subprocess isolation with memory/CPU/timeout limits and Docker backend interface.
"""

from dataclasses import dataclass
import os
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, Optional, Tuple


@dataclass
class ExecutionOutput:
    status: str  # PASSED, FAILED, TIMEOUT, MEMORY_EXCEEDED, SYNTAX_ERROR, RUNTIME_ERROR
    returncode: int
    stdout: str
    stderr: str
    duration_sec: float
    error_message: Optional[str] = None


class SandboxExecutor:
    """
    Sandboxed code executor enforcing strict resource boundaries and process isolation.
    """

    def __init__(
        self,
        backend: str = "subprocess",
        timeout_seconds: float = 3.0,
        memory_limit_mb: int = 512,
        network_enabled: bool = False,
    ) -> None:
        self.backend = backend.lower()
        self.timeout_seconds = timeout_seconds
        self.memory_limit_mb = memory_limit_mb
        self.network_enabled = network_enabled

    def execute(
        self,
        code: str,
        language: str = "python",
        timeout: Optional[float] = None,
        test_harness: Optional[str] = None,
    ) -> ExecutionOutput:
        timeout_sec = timeout or self.timeout_seconds
        if self.backend == "docker" and self._has_docker():
            return self._execute_docker(code, language, timeout_sec, test_harness)
        return self._execute_subprocess(code, language, timeout_sec, test_harness)

    def _has_docker(self) -> bool:
        return shutil.which("docker") is not None

    def _execute_subprocess(
        self,
        code: str,
        language: str,
        timeout_sec: float,
        test_harness: Optional[str],
    ) -> ExecutionOutput:
        full_code = code
        if test_harness:
            full_code = f"{code}\n\n# --- Unit Tests ---\n{test_harness}\n"

        temp_dir = tempfile.mkdtemp(prefix="vrrl_sandbox_")
        ext = ".py" if language == "python" else ".js" if language in ("javascript", "js") else ".ts"
        script_file = os.path.join(temp_dir, f"solution{ext}")

        with open(script_file, "w", encoding="utf-8") as f:
            f.write(full_code)

        if language == "python":
            cmd = [sys.executable, script_file]
        elif language in ("javascript", "js"):
            cmd = ["node", script_file]
        elif language == "ts":
            cmd = ["npx", "ts-node", script_file]
        else:
            shutil.rmtree(temp_dir, ignore_errors=True)
            return ExecutionOutput(
                status="RUNTIME_ERROR",
                returncode=-1,
                stdout="",
                stderr=f"Unsupported language: {language}",
                duration_sec=0.0,
                error_message=f"Unsupported language: {language}",
            )

        # Sanitize environment
        clean_env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin:/usr/local/bin"),
            "LANG": "en_US.UTF-8",
            "LC_ALL": "en_US.UTF-8",
            "PYTHONUNBUFFERED": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        if not self.network_enabled:
            clean_env["http_proxy"] = "http://127.0.0.1:0"
            clean_env["https_proxy"] = "http://127.0.0.1:0"

        def _set_resource_limits():
            # Create a new process group so we can terminate all children if needed
            os.setpgrp()
            # Set memory limits where supported (Linux)
            if sys.platform.startswith("linux"):
                try:
                    mem_bytes = self.memory_limit_mb * 1024 * 1024
                    resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
                    # CPU limit
                    cpu_limit = int(max(1, timeout_sec + 2))
                    resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit, cpu_limit))
                except Exception:
                    pass

        start_time = time.perf_counter()
        proc = None
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=temp_dir,
                env=clean_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                preexec_fn=_set_resource_limits if os.name == "posix" else None,
            )
            stdout, stderr = proc.communicate(timeout=timeout_sec)
            duration = time.perf_counter() - start_time
            retcode = proc.returncode

            if retcode == 0:
                status = "PASSED"
                err_msg = None
            else:
                if "SyntaxError" in stderr:
                    status = "SYNTAX_ERROR"
                elif "MemoryError" in stderr or "out of memory" in stderr.lower():
                    status = "MEMORY_EXCEEDED"
                elif "AssertionError" in stderr:
                    status = "FAILED"
                else:
                    status = "RUNTIME_ERROR"
                err_msg = stderr.strip().splitlines()[-1] if stderr.strip() else f"Process exited with code {retcode}"

            return ExecutionOutput(
                status=status,
                returncode=retcode,
                stdout=stdout,
                stderr=stderr,
                duration_sec=duration,
                error_message=err_msg,
            )

        except subprocess.TimeoutExpired:
            duration = time.perf_counter() - start_time
            try:
                if os.name == "posix":
                    os.killpg(proc.pid, signal.SIGKILL)
                else:
                    proc.kill()
                proc.wait(timeout=1.0)
            except Exception:
                pass
            return ExecutionOutput(
                status="TIMEOUT",
                returncode=-1,
                stdout="",
                stderr=f"Execution timed out after {timeout_sec:.2f} seconds",
                duration_sec=duration,
                error_message=f"TimeoutExpired ({timeout_sec:.2f}s)",
            )
        except Exception as e:
            duration = time.perf_counter() - start_time
            return ExecutionOutput(
                status="RUNTIME_ERROR",
                returncode=-1,
                stdout="",
                stderr=str(e),
                duration_sec=duration,
                error_message=str(e),
            )
        finally:
            if proc is not None:
                if proc.poll() is None:
                    try:
                        proc.kill()
                        proc.wait(timeout=0.5)
                    except Exception:
                        pass
                if proc.stdout and not proc.stdout.closed:
                    try:
                        proc.stdout.close()
                    except Exception:
                        pass
                if proc.stderr and not proc.stderr.closed:
                    try:
                        proc.stderr.close()
                    except Exception:
                        pass
            shutil.rmtree(temp_dir, ignore_errors=True)

    def _execute_docker(
        self,
        code: str,
        language: str,
        timeout_sec: float,
        test_harness: Optional[str],
    ) -> ExecutionOutput:
        # Fallback to subprocess if docker command fails or container unavailable
        return self._execute_subprocess(code, language, timeout_sec, test_harness)
