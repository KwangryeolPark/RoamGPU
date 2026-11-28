"""Resource matching, GPU allocation, and job dispatch scheduler."""

from __future__ import annotations

import base64
import shlex
from pathlib import Path

from roamgpu.config import RoamConfig, get_roamgpu_home
from roamgpu.db import Database
from roamgpu.models import Job, JobStatus, Worker, WorkerGPU, WorkerStatus
from roamgpu.sync import ensure_remote_workspace, sync_code, sync_dataset
from roamgpu.transport import get_transport

RUN_JOB_SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "roamgpu-run-job.sh"


def _gpu_is_eligible(gpu: WorkerGPU, job: Job) -> bool:
    if not job.share_gpu and gpu.allocated_job_id is not None:
        return False
    if job.req_vram_mb > 0 and gpu.vram_total_mb < job.req_vram_mb:
        return False
    if job.req_gpu_model and job.req_gpu_model.lower() not in gpu.model.lower():
        return False
    return True


def _worker_matches(worker: Worker, job: Job) -> list[int] | None:
    """Return eligible GPU indices if worker satisfies job constraints, else None."""
    if worker.status != WorkerStatus.ONLINE:
        return None
    if job.preferred_worker and job.preferred_worker != "auto":
        if job.preferred_worker not in {worker.worker_id, worker.name}:
            return None
    if job.req_labels:
        if not set(job.req_labels).issubset(set(worker.labels)):
            return None
    if job.req_cpu > 0 and worker.cpu_count < job.req_cpu:
        return None
    if job.req_ram_mb > 0 and worker.ram_free_mb < job.req_ram_mb:
        return None
    if job.req_gpus == 0:
        return []

    eligible = [g for g in worker.gpus if _gpu_is_eligible(g, job)]
    if len(eligible) < job.req_gpus:
        return None

    # Best-fit: pick GPUs with smallest sufficient VRAM first, then free slots
    eligible.sort(key=lambda g: (g.allocated_job_id is not None, g.vram_total_mb, g.gpu_index))
    return [g.gpu_index for g in eligible[: job.req_gpus]]


def select_worker_for_job(workers: list[Worker], job: Job) -> tuple[Worker, list[int]] | None:
    """Select the best worker and GPU indices for a pending job."""
    candidates: list[tuple[tuple[int, int, int], Worker, list[int]]] = []
    for w in workers:
        gpu_indices = _worker_matches(w, job)
        if gpu_indices is None:
            continue
        active_allocs = sum(
            1 for g in w.gpus if g.allocated_job_id is not None or len(g.shared_job_ids) > 0
        )
        avg_vram = (
            sum(g.vram_total_mb for g in w.gpus if g.gpu_index in gpu_indices) // len(gpu_indices)
            if gpu_indices
            else 0
        )
        score = (active_allocs, avg_vram, len(w.gpus))
        candidates.append((score, w, gpu_indices))

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    _, best_worker, best_gpus = candidates[0]
    return best_worker, best_gpus


def dispatch_job(
    db: Database,
    job: Job,
    worker: Worker,
    gpu_indices: list[int],
    cfg: RoamConfig,
    home: Path | None = None,
) -> None:
    """Sync workspace/dataset if requested and launch the job on the target worker."""
    base_home = home or get_roamgpu_home()
    db.assign_job_to_worker(job.job_id, worker.worker_id, gpu_indices, job.share_gpu)
    transport = get_transport(worker, home=base_home)

    try:
        target_workdir = job.workdir or worker.workspace_path or cfg.workspace
        resolved_workdir = ensure_remote_workspace(transport, target_workdir)

        if job.sync_src:
            sync_code(transport, job.sync_src, resolved_workdir)
        if job.dataset_spec:
            sync_dataset(transport, job.dataset_spec)

        remote_job_dir = f"~/.roamgpu/jobs/{job.job_id}"
        cuda_devs = ",".join(str(i) for i in gpu_indices)
        pre_b64 = base64.b64encode(worker.pre_cmd.encode("utf-8")).decode("ascii") if worker.pre_cmd else ""
        cmd_b64 = base64.b64encode(job.command.encode("utf-8")).decode("ascii")

        runner_script = RUN_JOB_SCRIPT_PATH.read_text(encoding="utf-8")
        launch_cmd = (
            f"bash -s -- {shlex.quote(remote_job_dir)} {shlex.quote(resolved_workdir)} "
            f"{shlex.quote(cuda_devs)} {shlex.quote(pre_b64)} {shlex.quote(cmd_b64)} "
            f"<<'ROAMGPU_RUN_EOF'\n{runner_script}\nROAMGPU_RUN_EOF"
        )
        res = transport.exec(launch_cmd, timeout=30)
        if res.returncode != 0 or not res.stdout.strip():
            raise RuntimeError(f"Job launch failed: {res.stderr.strip() or res.stdout.strip()}")

        remote_pid = int(res.stdout.strip().splitlines()[-1])
        db.update_job_state(
            job.job_id,
            JobStatus.RUNNING,
            remote_pid=remote_pid,
            remote_job_dir=remote_job_dir,
        )
    except Exception as exc:
        db.update_job_state(job.job_id, JobStatus.FAILED, error_message=str(exc))


def schedule_pending_jobs(db: Database, cfg: RoamConfig, home: Path | None = None) -> int:
    """Attempt to schedule all PENDING jobs (FIFO). Returns count dispatched."""
    pending = db.list_jobs(status=JobStatus.PENDING)
    pending.sort(key=lambda j: j.created_at)
    dispatched = 0
    for job in pending:
        workers = db.list_workers()
        match = select_worker_for_job(workers, job)
        if match is None:
            continue
        worker, gpu_indices = match
        dispatch_job(db, job, worker, gpu_indices, cfg, home=home)
        dispatched += 1
    return dispatched
