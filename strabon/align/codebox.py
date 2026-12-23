"""
Run model-written Python against tests and report how many pass.

The code is untrusted. It runs in a separate interpreter with an empty
environment, a temporary folder, and limits on time, processor and file size.
On macOS sandbox-exec also denies the network, writes outside the folder and
reads of the home folder. On Linux a network namespace is used where the
kernel allows it. This stops accidents and casual misuse. It is not a barrier
against a determined attacker, so do not feed it code from strangers.
"""

from __future__ import annotations

import functools
import json
import os
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

# The result line carries a random mark read from stdin before the candidate
# runs, so code that merely prints "all passed" or exits early scores zero.
_HARNESS = r'''
import json, os, sys
mark = sys.stdin.readline().strip()
job = json.loads(sys.stdin.readline())
out = os.dup(1)
null = os.open(os.devnull, os.O_WRONLY)
os.dup2(null, 1); os.dup2(null, 2)
space, passed, error = {"__name__": "candidate"}, 0, ""
try:
    exec(compile(job["code"], "candidate", "exec"), space)
    for test in job["tests"]:
        try:
            exec(compile(test, "test", "exec"), dict(space))
            passed += 1
        except BaseException as e:
            error = error or f"{type(e).__name__}: {e} in {test}"
except BaseException as e:
    error = f"{type(e).__name__}: {e}"
os.write(out, (mark + json.dumps({"passed": passed, "error": error[:300]}) + "\n").encode())
os._exit(0)
'''


def _limits(seconds: int):
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (seconds, seconds + 1))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, 1 << 20))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if sys.platform.startswith("linux"):
        resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))


@functools.lru_cache(maxsize=1)
def _linux_prefix() -> tuple[str, ...]:
    if shutil.which("unshare"):
        probe = subprocess.run(["unshare", "-rn", "true"], capture_output=True)
        if probe.returncode == 0:
            return ("unshare", "-rn")
    return ()


def _wrap(command: list[str], folder: str) -> list[str]:
    if sys.platform == "darwin" and shutil.which("sandbox-exec"):
        prefix, home = os.path.realpath(sys.base_prefix), os.path.realpath(Path.home())
        rules = ('(version 1)(allow default)(deny network*)'
                 f'(deny file-write*)(allow file-write* (subpath "{folder}") (literal "/dev/null"))'
                 f'(deny file-read-data (subpath "{home}"))'
                 f'(allow file-read* (subpath "{prefix}") (subpath "{folder}"))')
        return ["sandbox-exec", "-p", rules, *command]
    return [*_linux_prefix(), *command]


def run_tests(code: str, tests: list[str], seconds: int = 5) -> dict:
    """Return {"passed", "total", "error"}. Never raises because of the candidate."""
    mark = secrets.token_hex(16)
    python = os.path.realpath(getattr(sys, "_base_executable", sys.executable))
    failure = {"passed": 0, "total": len(tests), "error": "timed out or was killed"}
    with tempfile.TemporaryDirectory(prefix="strabon-") as folder:
        folder = os.path.realpath(folder)
        process = subprocess.Popen(
            _wrap([python, "-I", "-S", "-B", "-c", _HARNESS], folder), cwd=folder, text=True,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            env={"PATH": "/usr/bin:/bin", "LANG": "en_US.UTF-8", "TMPDIR": folder},
            start_new_session=True, preexec_fn=lambda: _limits(seconds))
        try:
            payload = json.dumps({"code": code, "tests": tests})
            stdout, stderr = process.communicate(f"{mark}\n{payload}\n", timeout=seconds + 5)
        except subprocess.TimeoutExpired:
            return failure
        finally:
            try:            # the group may hold children the candidate started
                os.killpg(process.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            process.wait()
    for line in stdout.splitlines():
        if line.startswith(mark):
            return {**json.loads(line[len(mark):]), "total": len(tests)}
    return {**failure, "error": (stderr.strip()[-200:] or failure["error"])}


def pass_rate(code: str, tests: list[str]) -> float:
    return run_tests(code, tests)["passed"] / max(1, len(tests))
