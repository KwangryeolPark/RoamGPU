"""Tests for GPU matching, exclusive allocation, and scheduling."""

from __future__ import annotations

from roamgpu.models import Job, TransportType, Worker, WorkerGPU, WorkerStatus
from roamgpu.scheduler import select_worker_for_job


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
