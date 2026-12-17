"""Exercise runner completion and GPU reassignment with real local processes."""

from __future__ import annotations

import os
import signal
import subprocess
import time
from pathlib import Path

import pytest

from roamgpu.config import RoamConfig
from roamgpu.db import Database
from roamgpu.models import Job, JobStatus, TransportType, Worker, WorkerGPU, WorkerStatus
from roamgpu.monitor import poll_running_jobs
from roamgpu.scheduler import JobDispatcher, schedule_pending_jobs


def local_queue(tmp_path, monkeypatch):
    worker_home = tmp_path / "worker"
    worker_home.mkdir()
    monkeypatch.setenv("HOME", str(worker_home))
    db = Database(tmp_path / "controller.db")
    db.upsert_worker(Worker("w1", "local", TransportType.LOCAL, WorkerStatus.ONLINE))
    db.sync_worker_gpus("w1", [WorkerGPU("w1", 0, "GPU-0", "Test GPU", 1024, 1024)])
    return db


def schedule(db, home):
    dispatcher = JobDispatcher(db, RoamConfig(workspace=str(home / "work")), home=home)
    try:
        return schedule_pending_jobs(db, dispatcher)
    finally:
        dispatcher.close()


def until_terminal(db, home, job_id):
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        poll_running_jobs(db, home=home)
        job = db.get_job(job_id)
        if job.status.is_terminal:
            return job
        time.sleep(0.05)
    pytest.fail(f"{job_id} did not finish: {db.get_job(job_id)}")


def assert_next_job_reuses_gpu(db, home):
    assert db.get_job("next").status == JobStatus.PENDING
    assert db.list_workers()[0].gpus[0].allocated_job_id is None
    assert schedule(db, home) == 1
    assert db.get_job("next").status == JobStatus.RUNNING
    assert db.list_workers()[0].gpus[0].allocated_job_id == "next"
    next_job = until_terminal(db, home, "next")
    assert next_job.status == JobStatus.COMPLETED
    assert next_job.exit_code == 0
    assert (home / "jobs" / "next" / "stdout.log").read_text().strip() == "0"
    assert db.list_workers()[0].gpus[0].allocated_job_id is None


@pytest.mark.parametrize(
    ("command", "status", "code"),
    [
        ("true", JobStatus.COMPLETED, 0),
        ("exec bash -c 'exit 0'", JobStatus.COMPLETED, 0),
        ("set -e; bash -c 'exit 23'; echo unreachable", JobStatus.FAILED, 23),
    ],
)
def test_runner_preserves_exit_code_and_releases_gpu(tmp_path, monkeypatch, command, status, code):
    db = local_queue(tmp_path, monkeypatch)
    db.create_job(Job("first", "first", command, req_gpus=1))
    db.create_job(Job("next", "next", 'echo "$CUDA_VISIBLE_DEVICES"', req_gpus=1))
    assert schedule(db, tmp_path) == 1
    assert db.get_job("next").status == JobStatus.PENDING
    assert db.list_workers()[0].gpus[0].allocated_job_id == "first"
    first = until_terminal(db, tmp_path, "first")
    assert first.status == status
    assert first.exit_code == code
    assert_next_job_reuses_gpu(db, tmp_path)


@pytest.mark.parametrize("reap_leader", [False, True], ids=["zombie-leader", "missing-leader"])
def test_monitor_keeps_gpu_until_last_live_group_member_exits(tmp_path, monkeypatch, reap_leader):
    db = local_queue(tmp_path, monkeypatch)
    db.create_job(Job("first", "first", "true", req_gpus=1))
    db.create_job(Job("next", "next", 'echo "$CUDA_VISIBLE_DEVICES"', req_gpus=1))
    job_dir = tmp_path / "worker" / ".roamgpu" / "jobs" / "first"
    job_dir.mkdir(parents=True)
    for name in ("stdout.log", "stderr.log"):
        (job_dir / name).touch()

    leader = subprocess.Popen(
        ["bash", "-c", 'sleep 60 </dev/null >/dev/null 2>&1 & echo "$!"'],
        start_new_session=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    child_pid = int(leader.stdout.readline())
    try:
        os.waitid(os.P_PID, leader.pid, os.WEXITED | os.WNOWAIT)
        if reap_leader:
            leader.wait()
        else:
            assert Path(f"/proc/{leader.pid}/stat").read_text().split(") ")[1][0] == "Z"
            os.kill(leader.pid, 0)

        (job_dir / "pid").write_text(f"{leader.pid}\n")
        assert db.assign_job_to_worker("first", "w1", [0], False)
        assert db.update_job_state("first", JobStatus.RUNNING, remote_pid=leader.pid)
        poll_running_jobs(db, home=tmp_path)
        assert db.get_job("first").status == JobStatus.RUNNING
        assert db.list_workers()[0].gpus[0].allocated_job_id == "first"
        assert schedule(db, tmp_path) == 0

        os.kill(child_pid, signal.SIGTERM)
        first = until_terminal(db, tmp_path, "first")
        assert first.status == JobStatus.FAILED
        assert first.exit_code is None
        assert "did not record an exit code" in first.error_message
        assert_next_job_reuses_gpu(db, tmp_path)
    finally:
        leader.stdout.close()
        try:
            os.killpg(leader.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        leader.wait(timeout=5)
