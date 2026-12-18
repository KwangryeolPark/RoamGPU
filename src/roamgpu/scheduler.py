"""Resource matching, GPU allocation, and job dispatch scheduler."""

from __future__ import annotations

import base64
import shlex
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from roamgpu.config import RoamConfig, get_roamgpu_home
from roamgpu.db import Database
from roamgpu.models import Job, JobStatus, Worker, WorkerGPU, WorkerStatus
from roamgpu.sync import dataset_destination, ensure_remote_workspace, sync_code, sync_dataset
from roamgpu.transport import Transport, get_transport

RUN_JOB_SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "roamgpu-run-job.sh"


def _gpu_is_eligible(gpu: WorkerGPU, job: Job) -> bool:
    if not job.share_gpu and (gpu.allocated_job_id is not None or gpu.shared_job_ids):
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


@dataclass
class Dispatch:
    transport: Transport
    workspace: str
    dataset_dir: str | None
    destinations: tuple[PurePosixPath, ...]


def _prepare_job(job: Job, worker: Worker, cfg: RoamConfig, home: Path) -> Dispatch:
    transport = get_transport(worker, home=home)
    workspace = ensure_remote_workspace(transport, job.workdir or worker.workspace_path or cfg.workspace)
    destinations = [PurePosixPath(workspace)] if job.sync_src else []
    dataset_dir = None
    if job.dataset_spec:
        _, target = dataset_destination(job.dataset_spec)
        dataset_dir = ensure_remote_workspace(transport, target)
        destinations.append(PurePosixPath(dataset_dir))
    return Dispatch(transport, workspace, dataset_dir, tuple(destinations))


def _is_syncing(db: Database, job_id: str) -> bool:
    current = db.get_job(job_id)
    return current is not None and current.status == JobStatus.SYNCING


def _fail_dispatch(db: Database, job_id: str, error: Exception) -> None:
    db.update_job_state(job_id, JobStatus.FAILED, error_message=str(error), expected_status=JobStatus.SYNCING)


def _launch_job(db: Database, job: Job, worker: Worker, gpu_indices: list[int], dispatch: Dispatch) -> None:
    if not _is_syncing(db, job.job_id):
        return
    transport = dispatch.transport
    if job.sync_src:
        sync_code(transport, job.sync_src, dispatch.workspace)
    if job.dataset_spec and _is_syncing(db, job.job_id):
        sync_dataset(transport, job.dataset_spec, resolved_dir=dispatch.dataset_dir)
    if not _is_syncing(db, job.job_id):
        return

    remote_job_dir = f"~/.roamgpu/jobs/{job.job_id}"
    cuda_devs = ",".join(str(i) for i in gpu_indices)
    pre_b64 = base64.b64encode(worker.pre_cmd.encode("utf-8")).decode("ascii") if worker.pre_cmd else ""
    cmd_b64 = base64.b64encode(job.command.encode("utf-8")).decode("ascii")
    runner_script = RUN_JOB_SCRIPT_PATH.read_text(encoding="utf-8")
    launch_cmd = (
        f"bash -s -- {shlex.quote(remote_job_dir)} {shlex.quote(dispatch.workspace)} "
        f"{shlex.quote(cuda_devs)} {shlex.quote(pre_b64)} {shlex.quote(cmd_b64)} "
        f"<<'ROAMGPU_RUN_EOF'\n{runner_script}\nROAMGPU_RUN_EOF"
    )
    if not db.begin_job_launch(job.job_id, remote_job_dir):
        return
    res = transport.exec(launch_cmd, timeout=30)
    if res.returncode != 0 or not res.stdout.strip():
        raise RuntimeError(f"Job launch failed: {res.stderr.strip() or res.stdout.strip()}")

    remote_pid = int(res.stdout.strip().splitlines()[-1])
    if not db.update_job_state(
        job.job_id,
        JobStatus.RUNNING,
        remote_pid=remote_pid,
        remote_job_dir=remote_job_dir,
        expected_status=JobStatus.SYNCING,
    ):
        db.update_job_state(
            job.job_id, JobStatus.CANCELLING, remote_pid=remote_pid, expected_status=JobStatus.CANCELLING,
        )


@dataclass
class QueuedDispatch:
    job: Job
    worker: Worker
    gpu_indices: list[int]
    preparation: Future[Dispatch]


class JobDispatcher:
    """Dispatch jobs in the background with FIFO transfers to overlapping directories."""

    def __init__(self, db: Database, cfg: RoamConfig, home: Path | None = None) -> None:
        self.db = db
        self.cfg = cfg
        self.home = home or get_roamgpu_home()
        self.pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="roamgpu-dispatch")
        self.queue: list[QueuedDispatch] = []
        self.active: dict[Future[None], tuple[QueuedDispatch, Dispatch]] = {}

    def submit(self, job: Job, worker: Worker, gpu_indices: list[int]) -> bool:
        if not self.db.assign_job_to_worker(job.job_id, worker.worker_id, gpu_indices, job.share_gpu):
            return False
        preparation = self.pool.submit(_prepare_job, job, worker, self.cfg, self.home)
        self.queue.append(QueuedDispatch(job, worker, gpu_indices, preparation))
        return True

    def advance(self) -> None:
        destinations: dict[str, list[PurePosixPath]] = {}
        for future, (queued, dispatch) in list(self.active.items()):
            if future.done():
                del self.active[future]
                try:
                    future.result()
                except Exception as exc:
                    _fail_dispatch(self.db, queued.job.job_id, exc)
            else:
                destinations.setdefault(queued.worker.worker_id, []).extend(dispatch.destinations)

        waiting: list[QueuedDispatch] = []
        unresolved: set[str] = set()
        for queued in self.queue:
            worker_id = queued.worker.worker_id
            job = queued.job
            if not queued.preparation.done():
                waiting.append(queued)
                if job.sync_src or job.dataset_spec:
                    unresolved.add(worker_id)
                continue
            try:
                dispatch = queued.preparation.result()
            except Exception as exc:
                _fail_dispatch(self.db, job.job_id, exc)
                continue
            if not _is_syncing(self.db, job.job_id):
                continue

            occupied = destinations.setdefault(worker_id, [])
            overlaps = any(
                path.is_relative_to(other) or other.is_relative_to(path)
                for path in dispatch.destinations
                for other in occupied
            )
            occupied.extend(dispatch.destinations)
            if overlaps or (dispatch.destinations and worker_id in unresolved):
                waiting.append(queued)
                continue

            future = self.pool.submit(_launch_job, self.db, job, queued.worker, queued.gpu_indices, dispatch)
            self.active[future] = (queued, dispatch)
        self.queue = waiting

    def dispatching_job_ids(self) -> set[str]:
        return {queued.job.job_id for queued in self.queue} | {
            queued.job.job_id for queued, _ in self.active.values()
        }

    def close(self) -> None:
        """Finish accepted dispatches before releasing the controller on shutdown."""
        try:
            while self.queue or self.active:
                self.advance()
                unfinished = [queued.preparation for queued in self.queue if not queued.preparation.done()]
                unfinished.extend(future for future in self.active if not future.done())
                if unfinished:
                    wait(unfinished, return_when=FIRST_COMPLETED)
        finally:
            self.pool.shutdown()


def schedule_pending_jobs(db: Database, dispatcher: JobDispatcher) -> int:
    """Reserve resources in FIFO order and queue file transfers and remote launches."""
    pending = sorted(db.list_jobs(status=JobStatus.PENDING), key=lambda job: job.created_at)
    dispatched = 0
    for job in pending:
        match = select_worker_for_job(db.list_workers(), job)
        if match is not None and dispatcher.submit(job, *match):
            dispatched += 1
    dispatcher.advance()
    return dispatched
