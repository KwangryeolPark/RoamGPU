"""Worker hardware and OS resource discovery."""

from __future__ import annotations

import json
import time
from pathlib import Path

from roamgpu.db import Database
from roamgpu.models import Worker, WorkerGPU, WorkerStatus
from roamgpu.transport import get_transport

PROBE_SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "roamgpu-probe.sh"


def load_probe_script() -> str:
    """Load the POSIX probe script content."""
    return PROBE_SCRIPT_PATH.read_text(encoding="utf-8")


def probe_worker(db: Database, worker: Worker, home: Path | None = None) -> bool:
    """Run resource discovery on a worker and update DB inventory & heartbeat."""
    transport = get_transport(worker, home=home)
    script = load_probe_script()
    res = transport.exec(f"bash -s <<'ROAMGPU_PROBE_EOF'\n{script}\nROAMGPU_PROBE_EOF", timeout=20)
    if res.returncode != 0 or not res.stdout.strip():
        return False

    try:
        data = json.loads(res.stdout.strip().splitlines()[-1])
    except json.JSONDecodeError:
        return False

    now = time.time()
    worker.hostname = data.get("hostname", worker.hostname)
    worker.os_info = data.get("os_info", worker.os_info)
    worker.cpu_count = int(data.get("cpu_count", 0))
    worker.ram_total_mb = int(data.get("ram_total_mb", 0))
    worker.ram_free_mb = int(data.get("ram_free_mb", 0))
    worker.last_heartbeat = now
    if worker.status in {WorkerStatus.REGISTERED, WorkerStatus.STALE, WorkerStatus.OFFLINE}:
        worker.status = WorkerStatus.ONLINE

    gpus = [
        WorkerGPU(
            worker_id=worker.worker_id,
            gpu_index=int(g["index"]),
            gpu_uuid=g.get("uuid", ""),
            model=g.get("model", "Unknown"),
            vram_total_mb=int(g.get("vram_total_mb", 0)),
            vram_free_mb=int(g.get("vram_free_mb", 0)),
            vram_used_mb=g.get("vram_used_mb"),
            utilization_percent=g.get("utilization_percent"),
        )
        for g in data.get("gpus", [])
    ]

    db.upsert_worker(worker)
    db.sync_worker_gpus(worker.worker_id, gpus)
    return True
