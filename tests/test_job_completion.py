"""Exercise runner completion and GPU reassignment with real local processes."""

from __future__ import annotations

import base64
import os
import signal
import subprocess
import time
from pathlib import Path

import pytest

from roamgpu.cli import gcancel
from roamgpu.config import RoamConfig
from roamgpu.db import Database
from roamgpu.models import Job, JobStatus, TransportType, Worker, WorkerGPU, WorkerStatus
from roamgpu.monitor import check_worker_health, poll_running_jobs, recover_interrupted_dispatches
from roamgpu.scheduler import RUN_JOB_SCRIPT_PATH, JobDispatcher, schedule_pending_jobs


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


def test_term_ignoring_job_holds_gpu_until_force_cancelled(tmp_path, monkeypatch):
    db = local_queue(tmp_path, monkeypatch)
    monkeypatch.setenv("ROAMGPU_HOME", str(tmp_path))
    db.create_job(Job("first", "first", "trap '' TERM; touch ready; sleep 30", req_gpus=1))
    db.create_job(Job("next", "next", 'echo "$CUDA_VISIBLE_DEVICES"', req_gpus=1))
    assert schedule(db, tmp_path) == 1
    remote_pid = db.get_job("first").remote_pid
    try:
        deadline = time.monotonic() + 5
        while not (tmp_path / "work" / "ready").exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert (tmp_path / "work" / "ready").exists()
        assert gcancel.main(["first"]) == 0
        poll_running_jobs(db, home=tmp_path)
        assert db.get_job("first").status == JobStatus.CANCELLING
        assert db.list_workers()[0].gpus[0].allocated_job_id == "first"
        assert schedule(db, tmp_path) == 0

        with monkeypatch.context() as inaccessible:
            inaccessible.setattr("roamgpu.cli.gcancel.poll_job", lambda *args, **kwargs: None)
            assert gcancel.main(["first", "--force"]) == 0
        assert db.get_job("first").cancel_force
        assert until_terminal(db, tmp_path, "first").status == JobStatus.CANCELLED
        assert_next_job_reuses_gpu(db, tmp_path)
    finally:
        try:
            os.killpg(remote_pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


@pytest.mark.parametrize("condition", ["offline", "draining"])
def test_offline_reservation_survives_and_draining_jobs_finish(tmp_path, monkeypatch, condition):
    db = local_queue(tmp_path, monkeypatch)
    db.create_job(Job("first", "first", "true", req_gpus=1))
    db.create_job(Job("next", "next", 'echo "$CUDA_VISIBLE_DEVICES"', req_gpus=1))
    assert schedule(db, tmp_path) == 1
    if condition == "offline":
        with monkeypatch.context() as offline:
            offline.setattr("roamgpu.monitor.probe_worker", lambda *args, **kwargs: False)
            check_worker_health(db, RoamConfig(), home=tmp_path)
            assert db.get_worker("w1").status == WorkerStatus.OFFLINE
            poll_running_jobs(db, home=tmp_path)
            assert db.get_job("first").status == JobStatus.RUNNING
            assert db.get_worker("w1").gpus[0].allocated_job_id == "first"
        db.update_worker_status("w1", WorkerStatus.ONLINE)
    else:
        db.update_worker_status("w1", WorkerStatus.DRAINING)

    assert until_terminal(db, tmp_path, "first").status == JobStatus.COMPLETED
    db.update_worker_status("w1", WorkerStatus.ONLINE)
    assert_next_job_reuses_gpu(db, tmp_path)


@pytest.mark.parametrize("started", [False, True], ids=["lost-before-launch", "lost-after-launch"])
def test_interrupted_dispatch_is_sealed_or_adopted(tmp_path, monkeypatch, started):
    db = local_queue(tmp_path, monkeypatch)
    db.create_job(Job("first", "first", "true", req_gpus=1))
    db.create_job(Job("next", "next", 'echo "$CUDA_VISIBLE_DEVICES"', req_gpus=1))
    assert db.assign_job_to_worker("first", "w1", [0], False)
    remote_dir = "~/.roamgpu/jobs/first"
    if started:
        assert db.begin_job_launch("first", remote_dir)
    command = [
        "bash", str(RUN_JOB_SCRIPT_PATH), remote_dir, str(tmp_path / "work"), "0", "",
        base64.b64encode(b"true").decode("ascii"),
    ]
    if started:
        remote_pid = int(subprocess.check_output(command, text=True))

    recover_interrupted_dispatches(db, {"first"}, home=tmp_path)
    assert db.get_job("first").status == JobStatus.SYNCING
    db = Database(tmp_path / "controller.db")
    recover_interrupted_dispatches(db, set(), home=tmp_path)
    if started:
        assert db.get_job("first").remote_pid == remote_pid
        assert until_terminal(db, tmp_path, "first").status == JobStatus.COMPLETED
    else:
        assert db.get_job("first").status == JobStatus.FAILED
        assert subprocess.run(command, check=False).returncode != 0
        assert not (Path.home() / ".roamgpu/jobs/first/pid").exists()
    assert_next_job_reuses_gpu(db, tmp_path)


def test_terminal_state_rolls_back_if_gpu_release_fails(tmp_path, monkeypatch):
    db = local_queue(tmp_path, monkeypatch)
    db.create_job(Job("first", "first", "true", req_gpus=1))
    assert db.assign_job_to_worker("first", "w1", [0], False)
    assert db.update_job_state("first", JobStatus.RUNNING)

    def fail_release(*args):
        raise RuntimeError("injected release failure")

    with monkeypatch.context() as fault:
        fault.setattr(db, "_release_job_gpus", fail_release)
        with pytest.raises(RuntimeError, match="injected release"):
            db.update_job_state("first", JobStatus.COMPLETED)
    assert db.get_job("first").status == JobStatus.RUNNING
    assert db.get_worker("w1").gpus[0].allocated_job_id == "first"
    assert db.update_job_state("first", JobStatus.COMPLETED)
    assert db.get_worker("w1").gpus[0].allocated_job_id is None


def test_exclusive_job_cannot_take_shared_gpu(tmp_path, monkeypatch):
    db = local_queue(tmp_path, monkeypatch)
    db.create_job(Job("first", "first", "true", req_gpus=1, share_gpu=True))
    db.create_job(Job("next", "next", 'echo "$CUDA_VISIBLE_DEVICES"', req_gpus=1))
    assert db.assign_job_to_worker("first", "w1", [0], True)
    assert schedule(db, tmp_path) == 0
    assert not db.assign_job_to_worker("next", "w1", [0], False)
    assert db.update_job_state("first", JobStatus.COMPLETED)
    assert_next_job_reuses_gpu(db, tmp_path)
