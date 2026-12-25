"""OS-owned GPU leases shared by local UI workers and standalone CLIs.

The byte-range/file lock, rather than the diagnostic owner JSON, is authoritative.
Killing a worker releases its lease automatically; stale metadata cannot deadlock
the next task. This intentionally does not pretend to coordinate arbitrary Python
programs that do not use this entry point.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from functools import wraps
import json
import os
from pathlib import Path
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "logs" / "runtime"


class GpuBusyError(RuntimeError):
    pass


def gpu_exclusive(name):
    """Protect a synchronous engine entry without changing its signature."""
    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            with gpu_job(name):
                return function(*args, **kwargs)
        return wrapped
    return decorate


def _write(path: Path, value: dict):
    temporary = path.with_suffix("." + uuid.uuid4().hex + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def gpu_owner() -> dict:
    try:
        return json.loads((RUNTIME / "gpu-owner.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


@contextmanager
def gpu_job(name: str, output_dir=None, timeout: float = 0):
    """Acquire one machine-wide workflow lease, or fail with an actionable error.

    UI queues already serialize normal submissions. Independent CLIs fail fast
    rather than silently competing for VRAM. Optional bounded waits are available
    for batch callers. No caller should acquire this twice in the same process.
    """
    RUNTIME.mkdir(parents=True, exist_ok=True)
    lock_path = RUNTIME / "gpu.lock"
    with lock_path.open("a+b") as lease:
        lease.seek(0, 2)
        if lease.tell() == 0:
            lease.write(b"0")
            lease.flush()
        start = time.monotonic()
        acquired = False
        while not acquired:
            try:
                lease.seek(0)
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(lease.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(lease.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
            except (OSError, BlockingIOError) as error:
                if time.monotonic() - start >= timeout:
                    owner = gpu_owner()
                    raise GpuBusyError(
                        "显卡正由另一项工作使用：" + str(owner.get("name", "其他音频任务"))
                        + "。请等它完成后重试。"
                    ) from error
                time.sleep(0.25)
        owner = {"name": str(name), "pid": os.getpid(),
                 "output_dir": str(output_dir) if output_dir else None,
                 "started_at": datetime.now(timezone.utc).isoformat(), "state": "running"}
        try:
            _write(RUNTIME / "gpu-owner.json", owner)
            yield owner
        finally:
            owner.update(state="released", finished_at=datetime.now(timezone.utc).isoformat())
            # Diagnostics must never mask an inference failure or retain the lock.
            try:
                _write(RUNTIME / "gpu-owner.json", owner)
            except OSError:
                pass
            finally:
                lease.seek(0)
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(lease.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(lease.fileno(), fcntl.LOCK_UN)
