"""Tests for SQLite WAL persistence and state transitions."""

from __future__ import annotations

import time
from pathlib import Path

from roamgpu.db import Database
from roamgpu.models import (
    Job,
    JobStatus,
    RegistrationToken,
    TransportType,
    Worker,
    WorkerGPU,
    WorkerStatus,
)


def test_worker_gpu_and_job_lifecycle(tmp_path: Path) -> None:
    db = Database(tmp_path / "controller.db")

    w = Worker(
        worker_id="w1",
        name="node-1",
        transport_type=TransportType.REVERSE_SSH,
        status=WorkerStatus.ONLINE,
        tunnel_port=22100,
        labels=["a100", "univ"],
        workspace_path="/tmp/ws",
        last_heartbeat=time.time(),
    )
    db.upsert_worker(w)
    db.sync_worker_gpus(
        "w1",
        [
            WorkerGPU("w1", 0, "GPU-0", "NVIDIA A100", 81920, 80000),
            WorkerGPU("w1", 1, "GPU-1", "NVIDIA A100", 81920, 80000),
        ],
    )

    loaded = db.get_worker("node-1")
    assert loaded is not None
    assert len(loaded.gpus) == 2
    assert loaded.labels == ["a100", "univ"]

    job = Job(job_id="j1", name="train", command="python train.py", req_gpus=1)
    db.create_job(job)
    db.assign_job_to_worker("j1", "w1", [0], share_gpu=False)

    loaded_after = db.get_worker("w1")
    assert loaded_after is not None
    assert loaded_after.gpus[0].allocated_job_id == "j1"
    assert loaded_after.gpus[1].allocated_job_id is None

    db.update_job_state("j1", JobStatus.COMPLETED, exit_code=0)
    released = db.get_worker("w1")
    assert released is not None
    assert released.gpus[0].allocated_job_id is None


def test_token_consume_once(tmp_path: Path) -> None:
    db = Database(tmp_path / "controller.db")
    port = db.next_free_tunnel_port(22100, 22110)
    assert port == 22100

    tok = RegistrationToken(
        token="secret-tok",
        worker_name="lab-node",
        tunnel_port=port,
        expires_at=time.time() + 60,
    )
    db.create_token(tok)
    assert db.next_free_tunnel_port(22100, 22110) == 22101

    consumed = db.consume_token("secret-tok")
    assert consumed is not None
    assert consumed.worker_name == "lab-node"
    assert db.consume_token("secret-tok") is None
