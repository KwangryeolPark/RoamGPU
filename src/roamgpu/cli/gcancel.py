"""gcancel: Cancel a pending or running job."""

from __future__ import annotations

import argparse
import sys

from roamgpu.config import ensure_runtime_dirs
from roamgpu.db import Database
from roamgpu.models import JobStatus
from roamgpu.monitor import poll_job


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="gcancel", description="Cancel a RoamGPU job.")
    p.add_argument("job_id", help="Job ID to cancel")
    p.add_argument("--force", action="store_true", help="Send SIGKILL immediately")
    args = p.parse_args(argv)

    base = ensure_runtime_dirs()
    db = Database(base / "controller.db")
    job = db.get_job(args.job_id)
    if not job:
        print(f"Job not found: {args.job_id}", file=sys.stderr)
        return 1

    if job.status.is_terminal:
        print(f"Job {job.job_id} is already {job.status.value}.")
        return 0

    state = db.request_job_cancel(job.job_id, force=args.force)
    if state == JobStatus.CANCELLING:
        current = db.get_job(job.job_id)
        worker = db.get_worker(current.worker_id) if current.worker_id else None
        if worker and current.status == JobStatus.CANCELLING:
            poll_job(db, worker, current, home=base)
        state = db.get_job(job.job_id).status
    if state == JobStatus.CANCELLING:
        print(f"Cancellation requested for {job.job_id}; resources remain reserved until the worker confirms exit.")
    else:
        print(f"Job {job.job_id} is {state.value}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
