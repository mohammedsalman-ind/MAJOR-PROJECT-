"""
Background job store.

Why jobs at all: embedding an 8-minute video at 1 fps is ~480 forward passes
through DINOv2-base. On the GPU box that is seconds; on CPU it is minutes. Either
way it cannot sit inside a request, and torch inference is synchronous CPU work,
so it must not run on the event loop or it blocks every other request including
/health.

A single-worker executor is deliberate. Two concurrent torch jobs on one CPU do
not go twice as fast, they thrash cache and double peak memory (each job holds
its decoded frames -- ~137 MB for an 8-min clip). Queue instead.

In-memory is sufficient for a single-user local service: restarting the process
drops history, which is the correct amount of durability for something whose
results are cheap to recompute. Swap for Redis when there is a second user.
"""

import threading
import time
import traceback
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from backend.config import settings


class JobCancelled(Exception):
    """Raised inside a worker when the job has been cancelled."""


@dataclass
class Job:
    id: str
    state: str = "queued"
    stage: str | None = None
    processed: int = 0
    total: int = 0
    result: Any = None
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    cleanup: Callable[[], None] | None = None
    cancelled: bool = False

    @property
    def percent(self) -> float:
        if self.state == "done":
            return 100.0
        if not self.total:
            return 0.0
        return round(100.0 * self.processed / self.total, 1)

    def status(self) -> dict:
        return {
            "job_id": self.id,
            "state": self.state,
            "stage": self.stage,
            "processed": self.processed,
            "total": self.total,
            "percent": self.percent,
            "created_at": self.created_at,
            "finished_at": self.finished_at,
            "error": self.error,
        }


class JobStore:
    def __init__(self):
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(
            max_workers=settings.max_concurrent_jobs,
            thread_name_prefix="ww-infer",
        )

    def submit(self, fn: Callable[..., Any], cleanup=None) -> Job:
        """
        `fn` is called with a single `progress(stage, done, total)` callable.
        It runs on the pool, never on the event loop.
        """
        job = Job(id=uuid.uuid4().hex[:12], cleanup=cleanup)
        with self._lock:
            self._sweep_locked()
            self._jobs[job.id] = job

        def progress(stage, done=0, total=0):
            # Also the cancellation checkpoint. It is called once per embedding
            # batch and at each stage boundary, so a cancel lands within one
            # batch rather than after the whole video. Cooperative, because a
            # torch forward pass cannot be interrupted from outside.
            if job.cancelled:
                raise JobCancelled(f"job {job.id} cancelled")
            job.stage = stage
            job.processed = done
            job.total = total

        def run():
            job.state = "running"
            try:
                job.result = fn(progress)
                job.state = "done"
            except JobCancelled:
                job.state = "cancelled"
                job.error = "cancelled by client"
            except Exception as exc:
                job.state = "failed"
                job.error = f"{type(exc).__name__}: {exc}"
                traceback.print_exc()
            finally:
                job.finished_at = time.time()
                if job.cleanup:
                    try:
                        job.cleanup()
                    except Exception:
                        pass

        self._pool.submit(run)
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def cancel(self, job_id: str) -> bool:
        """
        Signal a running job to stop. The worker notices at its next progress
        checkpoint; it does not die instantly. Returns False if unknown.
        """
        job = self.get(job_id)
        if job is None:
            return False
        if job.state in ("queued", "running"):
            job.cancelled = True
        return True

    def delete(self, job_id: str) -> bool:
        """
        Cancel if still running, then drop the record.

        The worker closure holds its own reference to the Job, so the cancel
        flag is still observed after the store forgets about it -- otherwise
        deleting a running job would orphan a thread that runs to completion.
        """
        job = self.get(job_id)
        if job is None:
            return False
        if job.state in ("queued", "running"):
            job.cancelled = True
        with self._lock:
            self._jobs.pop(job_id, None)
        return True

    def _sweep_locked(self):
        """Drop finished jobs past their TTL so a long-lived process cannot grow
        without bound. Running jobs are never swept."""
        cutoff = time.time() - settings.job_ttl_s
        for jid in [
            j.id for j in self._jobs.values()
            if j.finished_at and j.finished_at < cutoff
        ]:
            self._jobs.pop(jid, None)

    def shutdown(self):
        self._pool.shutdown(wait=False, cancel_futures=True)


store = JobStore()
