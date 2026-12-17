"""Worker health monitor, running job reaper, and log collector."""

from __future__ import annotations

import shlex
import time
from pathlib import Path

from roamgpu.config import RoamConfig, get_roamgpu_home
from roamgpu.db import Database
from roamgpu.models import Job, JobStatus, Worker, WorkerStatus
from roamgpu.probe import probe_worker
from roamgpu.transport import get_transport


def pull_job_logs(worker: Worker, job: Job, home: Path | None = None) -> Path:
    """Sync stdout.log and stderr.log from worker to controller job directory."""
    base_home = home or get_roamgpu_home()
    local_job_dir = base_home / "jobs" / job.job_id
    local_job_dir.mkdir(parents=True, exist_ok=True)
    transport = get_transport(worker, home=base_home)
    remote_dir = job.remote_job_dir or f"~/.roamgpu/jobs/{job.job_id}"
    for fname in ("stdout.log", "stderr.log"):
        transport.rsync_pull(f"{remote_dir}/{fname}", str(local_job_dir / fname))
    return local_job_dir


def check_worker_health(db: Database, cfg: RoamConfig, home: Path | None = None) -> None:
    """Probe workers and transition stale/offline workers."""
    now = time.time()
    for worker in db.list_workers():
        if worker.status == WorkerStatus.DRAINING:
            probe_worker(db, worker, home=home)
            continue
        if worker.status == WorkerStatus.REMOVED:
            continue

        ok = probe_worker(db, worker, home=home)
        if not ok:
            elapsed = now - worker.last_heartbeat if worker.last_heartbeat else cfg.offline_timeout_sec + 1
            if elapsed >= cfg.offline_timeout_sec:
                if worker.status != WorkerStatus.OFFLINE:
                    db.update_worker_status(worker.worker_id, WorkerStatus.OFFLINE)
                    _mark_worker_jobs_lost(db, worker.worker_id)
            elif elapsed >= cfg.stale_timeout_sec:
                if worker.status != WorkerStatus.STALE:
                    db.update_worker_status(worker.worker_id, WorkerStatus.STALE)


def _mark_worker_jobs_lost(db: Database, worker_id: str) -> None:
    for job in db.list_jobs(include_terminal=False, worker_id=worker_id):
        if job.status in {JobStatus.RUNNING, JobStatus.SYNCING}:
            db.update_job_state(
                job.job_id,
                JobStatus.LOST,
                error_message="Worker went offline unexpectedly.",
            )


def poll_running_jobs(db: Database, home: Path | None = None) -> None:
    """Check running jobs on ONLINE/STALE workers for completion or unexpected exit."""
    workers_by_id = {w.worker_id: w for w in db.list_workers()}
    for job in db.list_jobs(status=JobStatus.RUNNING):
        if not job.worker_id or job.worker_id not in workers_by_id:
            continue
        worker = workers_by_id[job.worker_id]
        if worker.status not in {WorkerStatus.ONLINE, WorkerStatus.STALE}:
            continue

        transport = get_transport(worker, home=home)
        remote_dir = job.remote_job_dir or f"~/.roamgpu/jobs/{job.job_id}"
        directory = (
            '"$HOME"/' + shlex.quote(remote_dir[2:])
            if remote_dir.startswith("~/")
            else shlex.quote(remote_dir)
        )
        check_cmd = f"""
job_dir={directory}
read_exit_code() {{
    local code
    code=$(cat -- "$job_dir/exit_code") || return 1
    printf 'DONE:%s\\n' "$code"
}}
if [ -f "$job_dir/exit_code" ]; then
    read_exit_code
    exit $?
fi
pid={job.remote_pid or 0}
if [ -r "$job_dir/pid" ]; then
    pid=$(cat -- "$job_dir/pid") || exit 1
fi
case "$pid" in
    ''|0|*[!0-9]*) exit 1 ;;
esac
processes=$(LC_ALL=C ps -e -o pgid= -o stat=) || exit 1
group_status=$(awk -v pgid="$pid" '
    $1 == pgid && $2 !~ /^[ZX]/ {{ alive = 1 }}
    END {{ print alive ? "ALIVE" : "GONE" }}
' <<< "$processes") || exit 1
if [ "$group_status" = GONE ] && [ -f "$job_dir/exit_code" ]; then
    read_exit_code
else
    printf '%s\\n' "$group_status"
fi
"""
        res = transport.exec(check_cmd, timeout=15)
        if res.returncode != 0:
            continue

        status_line = res.stdout.strip().splitlines()[-1] if res.stdout.strip() else ""
        if status_line.startswith("DONE:"):
            try:
                rc = int(status_line.split(":", 1)[1].strip())
            except ValueError:
                rc = 1
            pull_job_logs(worker, job, home=home)
            final_status = JobStatus.COMPLETED if rc == 0 else JobStatus.FAILED
            db.update_job_state(
                job.job_id, final_status, exit_code=rc, expected_status=JobStatus.RUNNING,
            )
        elif status_line == "GONE":
            pull_job_logs(worker, job, home=home)
            db.update_job_state(
                job.job_id,
                JobStatus.FAILED,
                error_message="Remote process group has no live processes and did not record an exit code.",
                expected_status=JobStatus.RUNNING,
            )
