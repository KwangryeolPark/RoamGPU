"""gqueue: Display job queue and statuses."""

from __future__ import annotations

import argparse
import sys

from roamgpu.cli.helpers import format_duration, print_table
from roamgpu.config import ensure_runtime_dirs
from roamgpu.db import Database
from roamgpu.models import JobStatus


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="gqueue", description="Show RoamGPU job queue.")
    p.add_argument("--all", action="store_true", help="Include completed/failed/cancelled jobs")
    p.add_argument("--worker", type=str, default=None, help="Filter by worker name or ID")
    args = p.parse_args(argv)

    base = ensure_runtime_dirs()
    db = Database(base / "controller.db")

    worker_filter = None
    if args.worker:
        w = db.get_worker(args.worker)
        worker_filter = w.worker_id if w else args.worker

    workers_map = {w.worker_id: w.name for w in db.list_workers(include_removed=True)}
    jobs = db.list_jobs(include_terminal=args.all, worker_id=worker_filter)
    if not jobs:
        print("No jobs in queue.")
        return 0

    rows = []
    for j in jobs:
        w_name = workers_map.get(j.worker_id or "", "-")
        gpus = ",".join(str(g) for g in j.allocated_gpus) if j.allocated_gpus else f"req:{j.req_gpus}"
        elapsed = format_duration(j.started_at or j.created_at, j.finished_at)
        rows.append([
            j.job_id,
            j.name[:20],
            j.status.value,
            w_name,
            gpus,
            elapsed,
            j.command[:40],
        ])
    print_table(["JOB_ID", "NAME", "STATE", "WORKER", "GPUS", "TIME", "COMMAND"], rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
