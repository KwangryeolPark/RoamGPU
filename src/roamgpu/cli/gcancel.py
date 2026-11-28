"""gcancel: Cancel a pending or running job."""

from __future__ import annotations

import argparse
import sys

from roamgpu.config import ensure_runtime_dirs
from roamgpu.db import Database
from roamgpu.models import JobStatus
from roamgpu.transport import get_transport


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

    if job.worker_id and job.status in {JobStatus.RUNNING, JobStatus.SYNCING}:
        worker = db.get_worker(job.worker_id)
        if worker:
            transport = get_transport(worker, home=base)
            remote_dir = job.remote_job_dir or f"~/.roamgpu/jobs/{job.job_id}"
            sig = "KILL" if args.force else "TERM"
            transport.exec(
                f"if [ -f {remote_dir}/pid ]; then "
                f"PID=$(cat {remote_dir}/pid); "
                f"kill -{sig} -- -$PID 2>/dev/null || kill -{sig} $PID 2>/dev/null || true; "
                f"fi",
                timeout=15,
            )

    db.update_job_state(job.job_id, JobStatus.CANCELLED, error_message="Cancelled by user")
    print(f"Cancelled job {job.job_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
