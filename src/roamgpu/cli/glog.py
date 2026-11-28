"""glog: View or stream job stdout/stderr logs."""

from __future__ import annotations

import argparse
import sys
import time

from roamgpu.config import ensure_runtime_dirs
from roamgpu.db import Database
from roamgpu.transport import get_transport


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="glog", description="Show or follow job logs.")
    p.add_argument("job_id", help="Job ID")
    p.add_argument("-f", "--follow", action="store_true", help="Follow log output while running")
    p.add_argument("--err", action="store_true", help="Show stderr instead of stdout")
    p.add_argument("-n", "--lines", type=int, default=100, help="Number of tail lines (default: 100)")
    args = p.parse_args(argv)

    base = ensure_runtime_dirs()
    db = Database(base / "controller.db")
    job = db.get_job(args.job_id)
    if not job:
        print(f"Job not found: {args.job_id}", file=sys.stderr)
        return 1

    fname = "stderr.log" if args.err else "stdout.log"
    local_log = base / "jobs" / job.job_id / fname

    if job.status.is_terminal and local_log.exists():
        lines = local_log.read_text(encoding="utf-8", errors="replace").splitlines()
        for line in lines[-args.lines :]:
            print(line)
        return 0

    if not job.worker_id:
        print(f"Job {job.job_id} is {job.status.value} (not yet assigned to a worker).")
        return 0

    worker = db.get_worker(job.worker_id)
    if not worker:
        print(f"Worker {job.worker_id} no longer exists.", file=sys.stderr)
        return 1

    transport = get_transport(worker, home=base)
    remote_dir = job.remote_job_dir or f"~/.roamgpu/jobs/{job.job_id}"
    remote_file = f"{remote_dir}/{fname}"

    if not args.follow:
        res = transport.exec(f"tail -n {args.lines} {remote_file} 2>/dev/null || true", timeout=15)
        if res.stdout:
            print(res.stdout, end="")
        elif job.error_message:
            print(f"[roamgpu] {job.error_message}")
        return 0

    # Simple portable follow loop over ControlMaster / local transport
    seen_lines = 0
    while True:
        res = transport.exec(f"cat {remote_file} 2>/dev/null || true", timeout=15)
        all_lines = res.stdout.splitlines()
        if len(all_lines) > seen_lines:
            for line in all_lines[seen_lines:]:
                print(line, flush=True)
            seen_lines = len(all_lines)

        refreshed = db.get_job(job.job_id)
        if refreshed and refreshed.status.is_terminal:
            break
        time.sleep(1.5)
    return 0


if __name__ == "__main__":
    sys.exit(main())
