"""Tests for the built-in lightweight Web UI HTTP server."""

from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path

from roamgpu.db import Database
from roamgpu.models import Job, TransportType, Worker, WorkerGPU, WorkerStatus
from roamgpu.web import create_web_server


def test_web_ui_endpoints(tmp_path: Path) -> None:
    db_path = tmp_path / "controller.db"
    db = Database(db_path)
    db.upsert_worker(
        Worker(
            worker_id="w1",
            name="demo-node",
            transport_type=TransportType.LOCAL,
            status=WorkerStatus.ONLINE,
            cpu_count=8,
            ram_total_mb=32768,
            workspace_path="/tmp/ws",
        )
    )
    db.sync_worker_gpus("w1", [WorkerGPU("w1", 0, "GPU-0", "Tesla T4", 15360, 15000)])
    db.create_job(Job(job_id="job1", name="demo", command="python train.py"))

    server = create_web_server(db_path=db_path, home=tmp_path, host="127.0.0.1", port=0)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        html = urllib.request.urlopen(f"{base}/").read().decode("utf-8")
        assert "RoamGPU Cluster Monitor" in html

        ov = json.loads(urllib.request.urlopen(f"{base}/api/overview").read())
        assert ov["workers_online"] == 1
        assert ov["gpus_total"] == 1
        assert ov["jobs_pending"] == 1

        workers = json.loads(urllib.request.urlopen(f"{base}/api/workers").read())
        assert workers[0]["name"] == "demo-node"

        jobs = json.loads(urllib.request.urlopen(f"{base}/api/jobs").read())
        assert jobs[0]["job_id"] == "job1"
    finally:
        server.shutdown()
        server.server_close()
