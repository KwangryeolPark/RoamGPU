"""Tests for GPU matching, exclusive allocation, and scheduling."""

from __future__ import annotations

import time
from pathlib import Path
from threading import Event

from roamgpu import scheduler
from roamgpu.config import RoamConfig
from roamgpu.db import Database
from roamgpu.models import Job, JobStatus, TransportType, Worker, WorkerGPU, WorkerStatus
from roamgpu.scheduler import select_worker_for_job
from roamgpu.transport import ExecResult


def _make_worker(
    wid: str,
    name: str,
    gpus: list[tuple[int, str, int, str | None]],
    labels: list[str] | None = None,
    cpu: int = 16,
    ram_free_mb: int = 32768,
    status: WorkerStatus = WorkerStatus.ONLINE,
) -> Worker:
    return Worker(
        worker_id=wid,
        name=name,
        transport_type=TransportType.DIRECT_SSH,
        status=status,
        cpu_count=cpu,
        ram_total_mb=ram_free_mb,
        ram_free_mb=ram_free_mb,
        labels=labels or [],
        gpus=[
            WorkerGPU(
                worker_id=wid,
                gpu_index=idx,
                gpu_uuid=f"UUID-{wid}-{idx}",
                model=model,
                vram_total_mb=vram,
                vram_free_mb=vram,
                allocated_job_id=alloc,
            )
            for idx, model, vram, alloc in gpus
        ],
    )


def test_exclusive_gpu_and_vram_matching() -> None:
    w_small = _make_worker("w1", "small", [(0, "RTX 3090", 24576, None)])
    w_big = _make_worker("w2", "big", [(0, "A100", 81920, None), (1, "A100", 81920, "other-job")])

    job = Job(job_id="j1", name="j1", command="echo hi", req_gpus=1, req_vram_mb=40000)
    match = select_worker_for_job([w_small, w_big], job)
    assert match is not None
    worker, gpu_ids = match
    assert worker.worker_id == "w2"
    assert gpu_ids == [0]  # GPU 1 is occupied


def test_gpu_sharing_allows_occupied_gpu_only_when_requested() -> None:
    w = _make_worker("w1", "node1", [(0, "A100", 81920, "existing-job")])

    exclusive_job = Job(job_id="j1", name="j1", command="echo hi", req_gpus=1, share_gpu=False)
    assert select_worker_for_job([w], exclusive_job) is None

    shared_job = Job(job_id="j2", name="j2", command="echo hi", req_gpus=1, share_gpu=True)
    match = select_worker_for_job([w], shared_job)
    assert match is not None
    assert match[1] == [0]


def test_label_and_model_filtering() -> None:
    w1 = _make_worker("w1", "n1", [(0, "RTX 4090", 24576, None)], labels=["lab"])
    w2 = _make_worker("w2", "n2", [(0, "A100-SXM", 81920, None)], labels=["univ"])

    job = Job(
        job_id="j1",
        name="j1",
        command="echo hi",
        req_gpus=1,
        req_gpu_model="a100",
        req_labels=["univ"],
    )
    match = select_worker_for_job([w1, w2], job)
    assert match is not None
    assert match[0].worker_id == "w2"


def test_dispatch_overlaps_only_independent_transfers(tmp_path: Path, monkeypatch) -> None:
    db = Database(tmp_path / "controller.db")
    first_worker = _make_worker("w1", "node1", [(0, "A100", 80000, None), (1, "A100", 80000, None)])
    second_worker = _make_worker("w2", "node2", [(0, "A100", 80000, None)])
    for worker in (first_worker, second_worker):
        db.upsert_worker(worker)
        db.sync_worker_gpus(worker.worker_id, worker.gpus)

    class FakeTransport:
        def ensure_dir(self, path):
            return ExecResult(0, path.replace("~/", "/root/"), "")

        def exec(self, command, timeout):
            return ExecResult(0, "123", "")

    entered = {name: Event() for name in ("first", "same", "other_folder", "other_worker", "cancelled")}
    release_first_copy = Event()

    def fake_sync(transport, source, destination):
        entered[source].set()
        if source == "first":
            assert release_first_copy.wait(timeout=10)

    monkeypatch.setattr(scheduler, "get_transport", lambda *args, **kwargs: FakeTransport())
    monkeypatch.setattr(scheduler, "sync_code", fake_sync)
    jobs = [
        ("first", "node1", "~/shared", 1),
        ("same", "node1", "/root/shared", 0),
        ("other_folder", "node1", "/root/other", 1),
        ("other_worker", "node2", "/root/shared", 1),
        ("cancelled", "node1", "/root/shared", 0),
    ]
    for sequence, (job_id, worker, path, gpus) in enumerate(jobs, start=1):
        db.create_job(Job(
            job_id=job_id,
            name=job_id,
            command="true",
            preferred_worker=worker,
            workdir=path,
            req_gpus=gpus,
            sync_src=job_id,
            created_at=sequence,
        ))

    dispatcher = scheduler.JobDispatcher(db, RoamConfig(), home=tmp_path)
    try:
        assert scheduler.schedule_pending_jobs(db, dispatcher) == len(jobs)
        deadline = time.monotonic() + 5
        while not all(entered[name].is_set() for name in ("first", "other_folder", "other_worker")):
            assert time.monotonic() < deadline
            dispatcher.advance()
            time.sleep(0.01)
        assert db.get_job("first").allocated_gpus == [0]
        assert db.get_job("other_folder").allocated_gpus == [1]
        assert db.get_job("same").status == JobStatus.SYNCING
        assert not entered["same"].is_set()
        assert db.update_job_state("cancelled", JobStatus.CANCELLED)
    finally:
        release_first_copy.set()
        dispatcher.close()
    assert entered["same"].is_set()
    assert not entered["cancelled"].is_set()
    assert db.get_job("cancelled").status == JobStatus.CANCELLED
    assert all(db.get_job(job_id).status == JobStatus.RUNNING for job_id, *_ in jobs[:-1])
