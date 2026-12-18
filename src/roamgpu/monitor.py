"""Worker health monitor, running job reaper, and log collector."""

from __future__ import annotations

import logging
import shlex
import subprocess
import time
from pathlib import Path

from roamgpu.config import RoamConfig, get_roamgpu_home
from roamgpu.db import Database
from roamgpu.models import Job, JobStatus, Worker, WorkerStatus
from roamgpu.probe import probe_worker
from roamgpu.transport import get_transport

logger = logging.getLogger(__name__)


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
                    # A failed probe cannot show that remote processes have stopped.
            elif elapsed >= cfg.stale_timeout_sec:
                if worker.status != WorkerStatus.STALE:
                    db.update_worker_status(worker.worker_id, WorkerStatus.STALE)


def _job_directory(remote_dir: str) -> str:
    if remote_dir.startswith("~/"):
        return '"$HOME"/' + shlex.quote(remote_dir[2:])
    return shlex.quote(remote_dir)


def recover_interrupted_dispatches(
    db: Database, dispatching: set[str], home: Path | None = None,
) -> None:
    """Reconcile reservations whose launcher is no longer tracked by the controller."""
    for status in (JobStatus.SYNCING, JobStatus.CANCELLING):
        for job in db.list_jobs(status=status):
            if job.job_id in dispatching or job.remote_pid is not None:
                continue
            worker = db.get_worker(job.worker_id) if job.worker_id else None
            if worker is None or worker.status not in {
                WorkerStatus.ONLINE, WorkerStatus.STALE, WorkerStatus.DRAINING,
            }:
                continue

            remote_dir = job.remote_job_dir or f"~/.roamgpu/jobs/{job.job_id}"
            command = f"""
job_dir={_job_directory(remote_dir)}
mkdir -p -- "$job_dir" || exit 1
exec 9>"$job_dir/launch.lock" || exit 1
flock -x -w 5 9 || exit 1
if [ -s "$job_dir/pid" ]; then
    printf 'PID:'
    cat -- "$job_dir/pid"
elif [ -f "$job_dir/exit_code" ]; then
    echo PID:0
else
    touch -- "$job_dir/launch.closed" && echo NOT_STARTED
fi
"""
            result = get_transport(worker, home=home).exec(command, timeout=15)
            if result.returncode != 0:
                continue
            lines = result.stdout.strip().splitlines()
            status_line = lines[-1] if lines else ""
            if status_line.startswith("PID:") and status_line[4:].isascii() and status_line[4:].isdigit():
                db.update_job_state(
                    job.job_id,
                    JobStatus.RUNNING if status == JobStatus.SYNCING else status,
                    remote_pid=int(status_line[4:]),
                    remote_job_dir=remote_dir,
                    error_message="",
                    expected_status=status,
                )
            elif status_line == "NOT_STARTED":
                cancelled = status == JobStatus.CANCELLING
                db.update_job_state(
                    job.job_id,
                    JobStatus.CANCELLED if cancelled else JobStatus.FAILED,
                    error_message="Cancelled by user" if cancelled else "Controller interrupted before the remote job started.",
                    expected_status=status,
                )


def poll_running_jobs(db: Database, home: Path | None = None) -> None:
    """Check execution and deferred cancellations on reachable workers."""
    workers = {worker.worker_id: worker for worker in db.list_workers()}
    for status in (JobStatus.RUNNING, JobStatus.CANCELLING):
        for job in db.list_jobs(status=status):
            worker = workers.get(job.worker_id)
            if worker and worker.status in {WorkerStatus.ONLINE, WorkerStatus.STALE, WorkerStatus.DRAINING}:
                poll_job(db, worker, job, home=home)


def poll_job(
    db: Database, worker: Worker, job: Job, home: Path | None = None,
) -> None:
    """Release the reservation only after the remote job or cancellation is confirmed."""
    if job.status == JobStatus.CANCELLING and job.remote_pid is None:
        # The dispatcher or its recovery pass still owns the launch handshake.
        return
    cancelling = job.status == JobStatus.CANCELLING
    transport = get_transport(worker, home=home)
    remote_dir = job.remote_job_dir or f"~/.roamgpu/jobs/{job.job_id}"
    check_cmd = f"""
job_dir={_job_directory(remote_dir)}
cancel_signal={("KILL" if job.cancel_force else "TERM") if cancelling else ""}
read_exit_code() {{
    local code
    code=$(cat -- "$job_dir/exit_code") || return 1
    printf 'DONE:%s\\n' "$code"
}}
pid={job.remote_pid or 0}
if [ -z "$cancel_signal" ] || [ "$pid" = 0 ]; then
    if [ -f "$job_dir/exit_code" ]; then
        read_exit_code
        exit $?
    fi
fi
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
if [ "$group_status" = ALIVE ] && [ -n "$cancel_signal" ]; then
    kill -"$cancel_signal" -- "-$pid" 2>/dev/null || exit 1
elif [ "$group_status" = GONE ] && [ -f "$job_dir/exit_code" ]; then
    read_exit_code
    exit $?
fi
printf '%s\\n' "$group_status"
"""
    result = transport.exec(check_cmd, timeout=15)
    if result.returncode != 0:
        return

    lines = result.stdout.strip().splitlines()
    status_line = lines[-1] if lines else ""
    if status_line == "GONE":
        code = None
        error = "Remote process group has no live processes and did not record an exit code."
    elif status_line.startswith("DONE:"):
        try:
            code = int(status_line[5:])
            error = ""
        except ValueError:
            code = None
            error = "Remote exit code file does not contain an integer."
    else:
        return

    state = JobStatus.COMPLETED if code == 0 else JobStatus.FAILED
    if cancelling:
        state = JobStatus.CANCELLED
        error = "Cancelled by user"
    if db.update_job_state(job.job_id, state, exit_code=code, error_message=error, expected_status=job.status):
        try:
            pull_job_logs(worker, job, home=home)
        except (OSError, subprocess.TimeoutExpired):
            logger.warning("Could not collect logs for job %s", job.job_id, exc_info=True)
