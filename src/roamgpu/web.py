"""Lightweight built-in Web UI server for monitoring RoamGPU workers and jobs."""

from __future__ import annotations

import json
import re
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from roamgpu.config import RoamConfig, get_roamgpu_home, load_config
from roamgpu.db import Database
from roamgpu.models import JobStatus, WorkerStatus
from roamgpu.transport import get_transport

DASHBOARD_HTML_PATH = Path(__file__).resolve().parent / "static" / "dashboard.html"


def build_overview_payload(db: Database, *, stale_timeout: int = RoamConfig().stale_timeout_sec) -> dict[str, Any]:
    now = time.time()
    workers = db.list_workers()
    jobs = db.list_jobs(include_terminal=True)
    online_workers = sum(1 for w in workers if w.status == WorkerStatus.ONLINE)
    total_gpus = sum(len(w.gpus) for w in workers)
    used_gpus = sum(
        1
        for w in workers
        for g in w.gpus
        if g.allocated_job_id is not None or len(g.shared_job_ids) > 0
    )
    measured_gpus = [
        g for w in workers
        if w.status in {WorkerStatus.ONLINE, WorkerStatus.DRAINING} and now - w.last_heartbeat <= stale_timeout
        for g in w.gpus
    ]
    gpu_utilization = [g.utilization_percent for g in measured_gpus if g.utilization_percent is not None]
    gpu_memory = [g for g in measured_gpus if g.vram_used_mb is not None and g.vram_total_mb > 0]
    running_jobs = sum(1 for j in jobs if j.status in {JobStatus.RUNNING, JobStatus.CANCELLING})
    pending_jobs = sum(1 for j in jobs if j.status == JobStatus.PENDING)
    return {
        "timestamp": now,
        "workers_online": online_workers,
        "workers_total": len(workers),
        "gpus_total": total_gpus,
        "gpus_used": used_gpus,
        "gpu_utilization_percent": sum(gpu_utilization) / len(gpu_utilization) if gpu_utilization else None,
        "gpu_utilization_samples": len(gpu_utilization),
        "gpu_vram_used_mb": sum(g.vram_used_mb or 0 for g in gpu_memory),
        "gpu_vram_total_mb": sum(g.vram_total_mb for g in gpu_memory),
        "gpu_vram_samples": len(gpu_memory),
        "jobs_running": running_jobs,
        "jobs_pending": pending_jobs,
    }


def build_workers_payload(db: Database) -> list[dict[str, Any]]:
    workers = db.list_workers()
    result = []
    for w in workers:
        result.append(
            {
                "worker_id": w.worker_id,
                "name": w.name,
                "status": w.status.value,
                "transport_type": w.transport_type.value,
                "hostname": w.hostname,
                "os_info": w.os_info,
                "cpu_count": w.cpu_count,
                "ram_total_mb": w.ram_total_mb,
                "ram_free_mb": w.ram_free_mb,
                "labels": w.labels,
                "workspace_path": w.workspace_path,
                "last_heartbeat": w.last_heartbeat,
                "gpus": [
                    {
                        "index": g.gpu_index,
                        "model": g.model,
                        "vram_total_mb": g.vram_total_mb,
                        "vram_free_mb": g.vram_free_mb,
                        "vram_used_mb": g.vram_used_mb,
                        "utilization_percent": g.utilization_percent,
                        "allocated_job_id": g.allocated_job_id,
                        "shared_job_ids": g.shared_job_ids,
                    }
                    for g in w.gpus
                ],
            }
        )
    return result


def build_jobs_payload(db: Database) -> list[dict[str, Any]]:
    workers_map = {w.worker_id: w.name for w in db.list_workers(include_removed=True)}
    jobs = db.list_jobs(include_terminal=True)
    return [
        {
            "job_id": j.job_id,
            "name": j.name,
            "status": j.status.value,
            "command": j.command,
            "worker_id": j.worker_id,
            "worker_name": workers_map.get(j.worker_id or "", "-"),
            "allocated_gpus": j.allocated_gpus,
            "req_gpus": j.req_gpus,
            "preferred_worker": workers_map.get(j.preferred_worker, j.preferred_worker) or "auto",
            "workdir": j.workdir,
            "exit_code": j.exit_code,
            "error_message": j.error_message,
            "created_at": j.created_at,
            "started_at": j.started_at,
            "finished_at": j.finished_at,
        }
        for j in jobs
    ]


def fetch_job_log_payload(db: Database, job_id: str, home: Path) -> dict[str, Any] | None:
    job = db.get_job(job_id)
    if not job:
        return None
    stdout_text = ""
    stderr_text = ""
    local_dir = home / "jobs" / job_id
    if job.status.is_terminal and (local_dir / "stdout.log").exists():
        stdout_text = (local_dir / "stdout.log").read_text(encoding="utf-8", errors="replace")
        if (local_dir / "stderr.log").exists():
            stderr_text = (local_dir / "stderr.log").read_text(encoding="utf-8", errors="replace")
    elif job.worker_id:
        worker = db.get_worker(job.worker_id)
        if worker:
            transport = get_transport(worker, home=home)
            remote_dir = job.remote_job_dir or f"~/.roamgpu/jobs/{job.job_id}"
            out_res = transport.exec(f"tail -n 200 {remote_dir}/stdout.log 2>/dev/null || true", timeout=10)
            err_res = transport.exec(f"tail -n 200 {remote_dir}/stderr.log 2>/dev/null || true", timeout=10)
            stdout_text = out_res.stdout
            stderr_text = err_res.stdout
    return {
        "job_id": job.job_id,
        "status": job.status.value,
        "stdout": stdout_text,
        "stderr": stderr_text,
        "error_message": job.error_message,
    }


def make_handler(db_path: Path, home: Path) -> type[BaseHTTPRequestHandler]:
    """Create a request handler bound to the given DB and home paths."""

    stale_timeout = load_config(home).stale_timeout_sec

    class RoamHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return  # Keep daemon logs quiet

        def _send_json(self, payload: object, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, html: str) -> None:
            body = html.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            db = Database(db_path)

            if path == "/" or path == "/index.html":
                self._send_html(DASHBOARD_HTML_PATH.read_text(encoding="utf-8"))
                return
            if path == "/api/overview":
                self._send_json(build_overview_payload(db, stale_timeout=stale_timeout))
                return
            if path == "/api/workers":
                self._send_json(build_workers_payload(db))
                return
            if path == "/api/jobs":
                self._send_json(build_jobs_payload(db))
                return

            m = re.fullmatch(r"/api/jobs/([A-Za-z0-9_-]+)/log", path)
            if m:
                payload = fetch_job_log_payload(db, m.group(1), home)
                if payload is None:
                    self._send_json({"error": "Job not found"}, status=HTTPStatus.NOT_FOUND)
                else:
                    self._send_json(payload)
                return

            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    return RoamHandler


def create_web_server(
    db_path: Path | None = None,
    home: Path | None = None,
    host: str = "127.0.0.1",
    port: int = 8080,
) -> ThreadingHTTPServer:
    base = home or get_roamgpu_home()
    resolved_db = db_path or (base / "controller.db")
    return ThreadingHTTPServer((host, port), make_handler(resolved_db, base))


def run_web_server(
    db_path: Path | None = None,
    home: Path | None = None,
    host: str = "127.0.0.1",
    port: int = 8080,
) -> None:
    server = create_web_server(db_path=db_path, home=home, host=host, port=port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def start_web_server_thread(
    db_path: Path | None = None,
    home: Path | None = None,
    host: str = "127.0.0.1",
    port: int = 8080,
) -> threading.Thread:
    server = create_web_server(db_path=db_path, home=home, host=host, port=port)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return t
