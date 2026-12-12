"""Process and resource limits for scoring generated Python on Linux."""

import math
import os
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from typing import Tuple

_STDERR_CAP = 64 * 1024

_LAUNCHER_SRC = """\
import resource, runpy, sys
def _lim(kind, soft, hard):
    try:
        resource.setrlimit(kind, (soft, hard))
    except (ValueError, OSError):
        pass  # e.g. RLIMIT_AS is not enforceable on macOS
_cpu, _mem, _fsz = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
_lim(resource.RLIMIT_CPU, _cpu, _cpu + 1)
_lim(resource.RLIMIT_FSIZE, _fsz, _fsz)
_lim(resource.RLIMIT_CORE, 0, 0)
_lim(resource.RLIMIT_AS, _mem, _mem)
_path = sys.argv[1]
sys.argv = [_path]
del resource, _lim, _cpu, _mem, _fsz
runpy.run_path(_path, run_name="__main__")
"""


def _kill_group(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        pass


def _wait_exited_unreaped(proc: subprocess.Popen, deadline: float) -> bool:
    """Wait for the child to exit WITHOUT reaping it (WNOWAIT), so its PID/PGID cannot be recycled before the
    group kill. Returns False on deadline. Falls back to Popen.wait where waitid/WNOWAIT is unavailable."""
    if hasattr(os, "waitid") and hasattr(os, "WNOWAIT"):
        delay = 0.002
        while True:
            try:
                info = os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
            except ChildProcessError:
                return True
            except OSError:
                break
            if info is not None and info.si_pid == proc.pid:
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(delay)
            delay = min(delay * 1.5, 0.02)
    try:
        proc.wait(timeout=max(0.0, deadline - time.monotonic()))
        return True
    except subprocess.TimeoutExpired:
        return False


def run_script_sandboxed(script_src: str, timeout: float, *, mem_gib: float = 8.0) -> Tuple[bool, str]:
    """Run `script_src` in an isolated child; return (passed, status). Never blocks longer than ~timeout+5 s."""
    workdir = tempfile.mkdtemp(prefix="evalplus_")
    nonce = secrets.token_hex(16)
    sentinel = os.path.join(workdir, "__evalplus_done__")
    footer = (
        "\n\n# --- rescore_evalplus completion sentinel ---\n"
        f"with open({sentinel!r}, 'w') as __rep_fh:\n    __rep_fh.write({nonce!r})\n"
    )
    script_path = os.path.join(workdir, "candidate_test.py")
    launcher_path = os.path.join(workdir, "launcher.py")
    with open(script_path, "w", encoding="utf-8") as fh:
        fh.write(script_src + footer)
    with open(launcher_path, "w", encoding="utf-8") as fh:
        fh.write(_LAUNCHER_SRC)
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": workdir,
        "TMPDIR": workdir,
        "LANG": "C.UTF-8",
        "PYTHONHASHSEED": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    limits = [str(int(math.ceil(timeout)) + 1), str(int(mem_gib * 1024 ** 3)), str(64 * 1024 ** 2)]
    try:
        for isolate in (True, False):  # retry without -I only if numpy is invisible in isolated mode (as evaluators.py)
            cmd = [sys.executable] + (["-I"] if isolate else []) + [launcher_path, script_path] + limits
            err_path = os.path.join(workdir, "stderr.txt")
            with open(err_path, "wb") as err_fh:
                proc = subprocess.Popen(cmd, cwd=workdir, env=env, stdin=subprocess.DEVNULL,
                                        stdout=subprocess.DEVNULL, stderr=err_fh, start_new_session=True)
                exited = _wait_exited_unreaped(proc, time.monotonic() + timeout)
                _kill_group(proc.pid)  # leader is alive or an unreaped zombie -> its PGID cannot have been recycled
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
            if not exited:
                return False, "TIMEOUT"
            rc = proc.returncode
            with open(err_path, "rb") as err_fh:
                err_head = err_fh.read(_STDERR_CAP)
            if rc != 0 and isolate and b"No module named 'numpy'" in err_head:
                continue
            if rc is None or rc != 0:
                if rc is not None and rc < 0 and -rc in (signal.SIGXCPU, signal.SIGKILL):
                    return False, "TIMEOUT"
                if b"MemoryError" in err_head:
                    return False, "MEMORY"
                return False, "FAIL"
            try:
                with open(sentinel, "r", encoding="utf-8") as fh:
                    ok = fh.read() == nonce
            except OSError:
                ok = False
            return (True, "PASS") if ok else (False, "EARLY_EXIT")
        return False, "EXEC_ERR"
    except Exception:
        return False, "EXEC_ERR"
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
