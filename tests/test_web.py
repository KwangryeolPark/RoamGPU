"""Tests for the built-in lightweight Web UI HTTP server."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import urllib.request
from pathlib import Path

from roamgpu.db import SCHEMA_SQL, Database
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
            last_heartbeat=time.time(),
            workspace_path="/tmp/ws",
        )
    )
    db.sync_worker_gpus("w1", [
        WorkerGPU("w1", 0, "GPU-0", "Tesla T4", 15360, 12000, vram_used_mb=3200, utilization_percent=40),
        WorkerGPU("w1", 1, "GPU-1", "Tesla T4", 15360, 15000, vram_used_mb=0, utilization_percent=0),
    ])
    db.upsert_worker(Worker("offline", "offline-node", TransportType.LOCAL, WorkerStatus.OFFLINE,
                            last_heartbeat=time.time()))
    db.sync_worker_gpus("offline", [
        WorkerGPU("offline", 0, "GPU-2", "Tesla T4", 15360, 100, vram_used_mb=15000, utilization_percent=99),
    ])
    db.create_job(Job(job_id="job1", name="demo", command="python train.py", preferred_worker="w1", req_gpus=2))

    server = create_web_server(db_path=db_path, home=tmp_path, host="127.0.0.1", port=0)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        html = urllib.request.urlopen(f"{base}/").read().decode("utf-8")
        assert "RoamGPU Cluster Monitor" in html
        assert 'id="stat-gpu-utilization"' in html
        assert 'id="stat-vram-used"' in html
        assert '<th>Required Resources</th>' in html

        ov = json.loads(urllib.request.urlopen(f"{base}/api/overview").read())
        assert ov["workers_online"] == 1
        assert ov["gpus_total"] == 3
        assert ov["gpu_utilization_percent"] == 20
        assert ov["gpu_utilization_samples"] == 2
        assert ov["gpu_vram_used_mb"] == 3200
        assert ov["gpu_vram_total_mb"] == 30720
        assert ov["gpu_vram_samples"] == 2
        assert ov["jobs_pending"] == 1

        workers = json.loads(urllib.request.urlopen(f"{base}/api/workers").read())
        assert workers[0]["name"] == "demo-node"

        jobs = json.loads(urllib.request.urlopen(f"{base}/api/jobs").read())
        assert jobs[0]["job_id"] == "job1"
        assert jobs[0]["preferred_worker"] == "demo-node"
        assert jobs[0]["req_gpus"] == 2
        assert jobs[0]["worker_name"] == "-"
        assert jobs[0]["allocated_gpus"] == []
    finally:
        server.shutdown()
        server.server_close()



def test_gpu_telemetry_migrates_existing_database(tmp_path: Path) -> None:
    db_path = tmp_path / "controller.db"
    old_schema = SCHEMA_SQL.replace("    vram_used_mb INTEGER,\n", "").replace("    utilization_percent INTEGER,\n", "")
    with sqlite3.connect(db_path) as conn:
        conn.executescript(old_schema)
        conn.execute("INSERT INTO workers(worker_id,name,transport_type,status) VALUES ('w1','node','local','ONLINE')")
        conn.execute("INSERT INTO jobs(job_id,name,command,status,worker_id) VALUES ('j1','job','true','RUNNING','w1')")
        conn.execute("INSERT INTO worker_gpus(worker_id,gpu_index,allocated_job_id) VALUES ('w1',0,'j1')")

    db = Database(db_path)
    assert db.get_job("j1").status.value == "RUNNING"
    gpu = db.get_worker("w1").gpus[0]
    assert gpu.allocated_job_id == "j1"
    assert gpu.vram_used_mb is None
    assert gpu.utilization_percent is None
