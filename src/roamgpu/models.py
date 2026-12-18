"""Core domain models and state enums for RoamGPU."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class WorkerStatus(StrEnum):
    """Lifecycle states of a compute worker."""

    REGISTERED = "REGISTERED"
    ONLINE = "ONLINE"
    STALE = "STALE"
    OFFLINE = "OFFLINE"
    DRAINING = "DRAINING"
    REMOVED = "REMOVED"


class TransportType(StrEnum):
    """Supported transport mechanisms from controller to worker."""

    LOCAL = "local"
    DIRECT_SSH = "direct_ssh"
    REVERSE_SSH = "reverse_ssh"


class JobStatus(StrEnum):
    """Lifecycle states of a scheduled job."""

    PENDING = "PENDING"
    SYNCING = "SYNCING"
    RUNNING = "RUNNING"
    CANCELLING = "CANCELLING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    LOST = "LOST"

    @property
    def is_terminal(self) -> bool:
        """Return True if the job will not transition further."""
        return self in {
            JobStatus.COMPLETED,
            JobStatus.FAILED,
            JobStatus.CANCELLED,
            JobStatus.LOST,
        }


@dataclass
class WorkerGPU:
    """Single GPU slot on a worker."""

    worker_id: str
    gpu_index: int
    gpu_uuid: str
    model: str
    vram_total_mb: int
    vram_free_mb: int = 0
    allocated_job_id: str | None = None
    shared_job_ids: list[str] = field(default_factory=list)
    vram_used_mb: int | None = None
    utilization_percent: int | None = None


@dataclass
class Worker:
    """Logical worker identity, transport endpoint, and resource inventory."""

    worker_id: str
    name: str
    transport_type: TransportType
    status: WorkerStatus = WorkerStatus.REGISTERED
    ssh_host: str = ""
    ssh_port: int = 22
    ssh_user: str = ""
    ssh_key_path: str = ""
    tunnel_port: int | None = None
    hostname: str = ""
    os_info: str = ""
    cpu_count: int = 0
    ram_total_mb: int = 0
    ram_free_mb: int = 0
    labels: list[str] = field(default_factory=list)
    workspace_path: str = ""
    pre_cmd: str = ""
    last_heartbeat: float = 0.0
    created_at: float = 0.0
    gpus: list[WorkerGPU] = field(default_factory=list)


@dataclass
class Job:
    """Scheduled GPU/compute job."""

    job_id: str
    name: str
    command: str
    status: JobStatus = JobStatus.PENDING
    req_gpus: int = 1
    req_vram_mb: int = 0
    req_gpu_model: str = ""
    req_cpu: int = 0
    req_ram_mb: int = 0
    req_labels: list[str] = field(default_factory=list)
    preferred_worker: str = ""
    share_gpu: bool = False
    workdir: str = ""
    sync_src: str = ""
    dataset_spec: str = ""
    worker_id: str | None = None
    allocated_gpus: list[int] = field(default_factory=list)
    remote_pid: int | None = None
    remote_job_dir: str = ""
    exit_code: int | None = None
    error_message: str = ""
    created_at: float = 0.0
    started_at: float | None = None
    finished_at: float | None = None
    cancel_force: bool = False


@dataclass
class RegistrationToken:
    """Short-lived token for outbound worker registration."""

    token: str
    worker_name: str
    labels: list[str] = field(default_factory=list)
    workspace_path: str = ""
    tunnel_port: int = 0
    expires_at: float = 0.0
    used: bool = False
