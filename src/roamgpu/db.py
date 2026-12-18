"""SQLite persistence layer (WAL mode) for RoamGPU controller."""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from roamgpu.config import ensure_runtime_dirs
from roamgpu.models import (
    Job,
    JobStatus,
    RegistrationToken,
    TransportType,
    Worker,
    WorkerGPU,
    WorkerStatus,
)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS workers (
    worker_id TEXT PRIMARY KEY,
    name TEXT UNIQUE NOT NULL,
    transport_type TEXT NOT NULL,
    status TEXT NOT NULL,
    ssh_host TEXT NOT NULL DEFAULT '',
    ssh_port INTEGER NOT NULL DEFAULT 22,
    ssh_user TEXT NOT NULL DEFAULT '',
    ssh_key_path TEXT NOT NULL DEFAULT '',
    tunnel_port INTEGER,
    hostname TEXT NOT NULL DEFAULT '',
    os_info TEXT NOT NULL DEFAULT '',
    cpu_count INTEGER NOT NULL DEFAULT 0,
    ram_total_mb INTEGER NOT NULL DEFAULT 0,
    ram_free_mb INTEGER NOT NULL DEFAULT 0,
    labels_json TEXT NOT NULL DEFAULT '[]',
    workspace_path TEXT NOT NULL DEFAULT '',
    pre_cmd TEXT NOT NULL DEFAULT '',
    last_heartbeat REAL NOT NULL DEFAULT 0,
    created_at REAL NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS worker_gpus (
    worker_id TEXT NOT NULL,
    gpu_index INTEGER NOT NULL,
    gpu_uuid TEXT NOT NULL DEFAULT '',
    model TEXT NOT NULL DEFAULT '',
    vram_total_mb INTEGER NOT NULL DEFAULT 0,
    vram_free_mb INTEGER NOT NULL DEFAULT 0,
    vram_used_mb INTEGER,
    utilization_percent INTEGER,
    allocated_job_id TEXT,
    shared_job_ids_json TEXT NOT NULL DEFAULT '[]',
    PRIMARY KEY (worker_id, gpu_index),
    FOREIGN KEY (worker_id) REFERENCES workers(worker_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    command TEXT NOT NULL,
    status TEXT NOT NULL,
    req_gpus INTEGER NOT NULL DEFAULT 1,
    req_vram_mb INTEGER NOT NULL DEFAULT 0,
    req_gpu_model TEXT NOT NULL DEFAULT '',
    req_cpu INTEGER NOT NULL DEFAULT 0,
    req_ram_mb INTEGER NOT NULL DEFAULT 0,
    req_labels_json TEXT NOT NULL DEFAULT '[]',
    preferred_worker TEXT NOT NULL DEFAULT '',
    share_gpu INTEGER NOT NULL DEFAULT 0,
    workdir TEXT NOT NULL DEFAULT '',
    sync_src TEXT NOT NULL DEFAULT '',
    dataset_spec TEXT NOT NULL DEFAULT '',
    worker_id TEXT,
    allocated_gpus_json TEXT NOT NULL DEFAULT '[]',
    remote_pid INTEGER,
    remote_job_dir TEXT NOT NULL DEFAULT '',
    exit_code INTEGER,
    error_message TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL DEFAULT 0,
    started_at REAL,
    finished_at REAL,
    cancel_force INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS tokens (
    token TEXT PRIMARY KEY,
    worker_name TEXT NOT NULL,
    labels_json TEXT NOT NULL DEFAULT '[]',
    workspace_path TEXT NOT NULL DEFAULT '',
    tunnel_port INTEGER NOT NULL,
    expires_at REAL NOT NULL,
    used INTEGER NOT NULL DEFAULT 0
);
"""


class Database:
    """Thread-safe SQLite wrapper using WAL mode and short-lived transactions."""

    def __init__(self, db_path: Path | None = None) -> None:
        if db_path is None:
            base = ensure_runtime_dirs()
            db_path = base / "controller.db"
        else:
            db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self.transaction() as conn:
            conn.executescript(SCHEMA_SQL)
            telemetry_columns = {"vram_used_mb", "utilization_percent"}
            existing = {row["name"] for row in conn.execute("PRAGMA table_info(worker_gpus)")}
            job_columns = {row["name"] for row in conn.execute("PRAGMA table_info(jobs)")}
            if telemetry_columns - existing or "cancel_force" not in job_columns:
                conn.execute("BEGIN IMMEDIATE")
                existing = {row["name"] for row in conn.execute("PRAGMA table_info(worker_gpus)")}
                for column in sorted(telemetry_columns - existing):
                    conn.execute(f"ALTER TABLE worker_gpus ADD COLUMN {column} INTEGER")
                job_columns = {row["name"] for row in conn.execute("PRAGMA table_info(jobs)")}
                if "cancel_force" not in job_columns:
                    conn.execute("ALTER TABLE jobs ADD COLUMN cancel_force INTEGER NOT NULL DEFAULT 0")

    # --- Workers ---

    def upsert_worker(self, w: Worker) -> None:
        now = time.time()
        created = w.created_at or now
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO workers (
                    worker_id, name, transport_type, status, ssh_host, ssh_port,
                    ssh_user, ssh_key_path, tunnel_port, hostname, os_info,
                    cpu_count, ram_total_mb, ram_free_mb, labels_json,
                    workspace_path, pre_cmd, last_heartbeat, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(worker_id) DO UPDATE SET
                    name=excluded.name,
                    transport_type=excluded.transport_type,
                    status=excluded.status,
                    ssh_host=excluded.ssh_host,
                    ssh_port=excluded.ssh_port,
                    ssh_user=excluded.ssh_user,
                    ssh_key_path=excluded.ssh_key_path,
                    tunnel_port=excluded.tunnel_port,
                    hostname=excluded.hostname,
                    os_info=excluded.os_info,
                    cpu_count=excluded.cpu_count,
                    ram_total_mb=excluded.ram_total_mb,
                    ram_free_mb=excluded.ram_free_mb,
                    labels_json=excluded.labels_json,
                    workspace_path=excluded.workspace_path,
                    pre_cmd=excluded.pre_cmd,
                    last_heartbeat=excluded.last_heartbeat
                """,
                (
                    w.worker_id,
                    w.name,
                    w.transport_type.value,
                    w.status.value,
                    w.ssh_host,
                    w.ssh_port,
                    w.ssh_user,
                    w.ssh_key_path,
                    w.tunnel_port,
                    w.hostname,
                    w.os_info,
                    w.cpu_count,
                    w.ram_total_mb,
                    w.ram_free_mb,
                    json.dumps(w.labels),
                    w.workspace_path,
                    w.pre_cmd,
                    w.last_heartbeat,
                    created,
                ),
            )

    def sync_worker_gpus(self, worker_id: str, gpus: list[WorkerGPU]) -> None:
        """Update GPU inventory while preserving active job allocations."""
        with self.transaction() as conn:
            existing = {
                row["gpu_index"]: (row["allocated_job_id"], row["shared_job_ids_json"])
                for row in conn.execute(
                    "SELECT gpu_index, allocated_job_id, shared_job_ids_json FROM worker_gpus WHERE worker_id=?",
                    (worker_id,),
                )
            }
            conn.execute("DELETE FROM worker_gpus WHERE worker_id=?", (worker_id,))
            for g in gpus:
                alloc_id, shared_json = existing.get(g.gpu_index, (g.allocated_job_id, json.dumps(g.shared_job_ids)))
                conn.execute(
                    """
                    INSERT INTO worker_gpus (
                        worker_id, gpu_index, gpu_uuid, model,
                        vram_total_mb, vram_free_mb, vram_used_mb, utilization_percent,
                        allocated_job_id, shared_job_ids_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        worker_id,
                        g.gpu_index,
                        g.gpu_uuid,
                        g.model,
                        g.vram_total_mb,
                        g.vram_free_mb,
                        g.vram_used_mb,
                        g.utilization_percent,
                        alloc_id,
                        shared_json,
                    ),
                )

    def _row_to_worker(self, conn: sqlite3.Connection, row: sqlite3.Row) -> Worker:
        gpu_rows = conn.execute(
            "SELECT * FROM worker_gpus WHERE worker_id=? ORDER BY gpu_index ASC",
            (row["worker_id"],),
        ).fetchall()
        gpus = [
            WorkerGPU(
                worker_id=gr["worker_id"],
                gpu_index=gr["gpu_index"],
                gpu_uuid=gr["gpu_uuid"],
                model=gr["model"],
                vram_total_mb=gr["vram_total_mb"],
                vram_free_mb=gr["vram_free_mb"],
                vram_used_mb=gr["vram_used_mb"],
                utilization_percent=gr["utilization_percent"],
                allocated_job_id=gr["allocated_job_id"],
                shared_job_ids=json.loads(gr["shared_job_ids_json"]),
            )
            for gr in gpu_rows
        ]
        return Worker(
            worker_id=row["worker_id"],
            name=row["name"],
            transport_type=TransportType(row["transport_type"]),
            status=WorkerStatus(row["status"]),
            ssh_host=row["ssh_host"],
            ssh_port=row["ssh_port"],
            ssh_user=row["ssh_user"],
            ssh_key_path=row["ssh_key_path"],
            tunnel_port=row["tunnel_port"],
            hostname=row["hostname"],
            os_info=row["os_info"],
            cpu_count=row["cpu_count"],
            ram_total_mb=row["ram_total_mb"],
            ram_free_mb=row["ram_free_mb"],
            labels=json.loads(row["labels_json"]),
            workspace_path=row["workspace_path"],
            pre_cmd=row["pre_cmd"],
            last_heartbeat=row["last_heartbeat"],
            created_at=row["created_at"],
            gpus=gpus,
        )

    def get_worker(self, name_or_id: str) -> Worker | None:
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM workers WHERE worker_id=? OR name=?",
                (name_or_id, name_or_id),
            ).fetchone()
            return self._row_to_worker(conn, row) if row else None

    def list_workers(self, include_removed: bool = False) -> list[Worker]:
        with self.transaction() as conn:
            query = "SELECT * FROM workers"
            if not include_removed:
                query += " WHERE status != 'REMOVED'"
            query += " ORDER BY created_at ASC"
            rows = conn.execute(query).fetchall()
            return [self._row_to_worker(conn, r) for r in rows]

    def update_worker_status(
        self, worker_id: str, status: WorkerStatus, heartbeat: float | None = None
    ) -> None:
        with self.transaction() as conn:
            if heartbeat is not None:
                conn.execute(
                    "UPDATE workers SET status=?, last_heartbeat=? WHERE worker_id=?",
                    (status.value, heartbeat, worker_id),
                )
            else:
                conn.execute(
                    "UPDATE workers SET status=? WHERE worker_id=?",
                    (status.value, worker_id),
                )

    def delete_worker(self, name_or_id: str) -> bool:
        with self.transaction() as conn:
            cur = conn.execute(
                "DELETE FROM workers WHERE worker_id=? OR name=?",
                (name_or_id, name_or_id),
            )
            return cur.rowcount > 0

    def next_free_tunnel_port(self, start: int, end: int) -> int:
        with self.transaction() as conn:
            used_w = {
                r["tunnel_port"]
                for r in conn.execute("SELECT tunnel_port FROM workers WHERE tunnel_port IS NOT NULL")
            }
            used_t = {
                r["tunnel_port"]
                for r in conn.execute("SELECT tunnel_port FROM tokens WHERE used=0")
            }
            used = used_w | used_t
            for port in range(start, end + 1):
                if port not in used:
                    return port
        raise RuntimeError("No free reverse tunnel ports available in configured range.")

    # --- Jobs & GPU Allocations ---

    def create_job(self, job: Job) -> None:
        now = time.time()
        created = job.created_at or now
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, name, command, status, req_gpus, req_vram_mb,
                    req_gpu_model, req_cpu, req_ram_mb, req_labels_json,
                    preferred_worker, share_gpu, workdir, sync_src, dataset_spec,
                    worker_id, allocated_gpus_json, remote_pid, remote_job_dir,
                    exit_code, error_message, created_at, started_at, finished_at, cancel_force
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job.job_id,
                    job.name,
                    job.command,
                    job.status.value,
                    job.req_gpus,
                    job.req_vram_mb,
                    job.req_gpu_model,
                    job.req_cpu,
                    job.req_ram_mb,
                    json.dumps(job.req_labels),
                    job.preferred_worker,
                    int(job.share_gpu),
                    job.workdir,
                    job.sync_src,
                    job.dataset_spec,
                    job.worker_id,
                    json.dumps(job.allocated_gpus),
                    job.remote_pid,
                    job.remote_job_dir,
                    job.exit_code,
                    job.error_message,
                    created,
                    job.started_at,
                    job.finished_at,
                    int(job.cancel_force),
                ),
            )

    def _row_to_job(self, r: sqlite3.Row) -> Job:
        return Job(
            job_id=r["job_id"],
            name=r["name"],
            command=r["command"],
            status=JobStatus(r["status"]),
            req_gpus=r["req_gpus"],
            req_vram_mb=r["req_vram_mb"],
            req_gpu_model=r["req_gpu_model"],
            req_cpu=r["req_cpu"],
            req_ram_mb=r["req_ram_mb"],
            req_labels=json.loads(r["req_labels_json"]),
            preferred_worker=r["preferred_worker"],
            share_gpu=bool(r["share_gpu"]),
            workdir=r["workdir"],
            sync_src=r["sync_src"],
            dataset_spec=r["dataset_spec"],
            worker_id=r["worker_id"],
            allocated_gpus=json.loads(r["allocated_gpus_json"]),
            remote_pid=r["remote_pid"],
            remote_job_dir=r["remote_job_dir"],
            exit_code=r["exit_code"],
            error_message=r["error_message"],
            created_at=r["created_at"],
            started_at=r["started_at"],
            finished_at=r["finished_at"],
            cancel_force=bool(r["cancel_force"]),
        )

    def get_job(self, job_id: str) -> Job | None:
        with self.transaction() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id=?", (job_id,)).fetchone()
            return self._row_to_job(row) if row else None

    def list_jobs(
        self,
        include_terminal: bool = True,
        worker_id: str | None = None,
        status: JobStatus | None = None,
    ) -> list[Job]:
        with self.transaction() as conn:
            clauses: list[str] = []
            params: list[object] = []
            if not include_terminal:
                clauses.append("status IN ('PENDING', 'SYNCING', 'RUNNING', 'CANCELLING')")
            if worker_id:
                clauses.append("worker_id=?")
                params.append(worker_id)
            if status:
                clauses.append("status=?")
                params.append(status.value)
            where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            rows = conn.execute(
                f"SELECT * FROM jobs {where} ORDER BY created_at DESC",
                params,
            ).fetchall()
            return [self._row_to_job(r) for r in rows]

    def assign_job_to_worker(
        self,
        job_id: str,
        worker_id: str,
        gpu_indices: list[int],
        share_gpu: bool,
    ) -> bool:
        """Atomically mark GPUs allocated and transition job to SYNCING."""
        with self.transaction() as conn:
            updated = conn.execute(
                """
                UPDATE jobs
                SET status=?, worker_id=?, allocated_gpus_json=?, started_at=?
                WHERE job_id=? AND status=?
                """,
                (
                    JobStatus.SYNCING.value, worker_id, json.dumps(gpu_indices), time.time(),
                    job_id, JobStatus.PENDING.value,
                ),
            )
            if not updated.rowcount:
                return False
            for idx in gpu_indices:
                if share_gpu:
                    row = conn.execute(
                        "SELECT shared_job_ids_json FROM worker_gpus WHERE worker_id=? AND gpu_index=?",
                        (worker_id, idx),
                    ).fetchone()
                    if row is None:
                        conn.rollback()
                        return False
                    shared = json.loads(row["shared_job_ids_json"])
                    if job_id not in shared:
                        shared.append(job_id)
                    conn.execute(
                        "UPDATE worker_gpus SET shared_job_ids_json=? WHERE worker_id=? AND gpu_index=?",
                        (json.dumps(shared), worker_id, idx),
                    )
                else:
                    allocated = conn.execute(
                        """
                        UPDATE worker_gpus SET allocated_job_id=?
                        WHERE worker_id=? AND gpu_index=? AND allocated_job_id IS NULL AND shared_job_ids_json='[]'
                        """,
                        (job_id, worker_id, idx),
                    )
                    if not allocated.rowcount:
                        conn.rollback()
                        return False
            return True

    def release_job_gpus(self, job_id: str) -> None:
        """Release any exclusive or shared GPU locks held by job_id."""
        with self.transaction() as conn:
            self._release_job_gpus(conn, job_id)

    @staticmethod
    def _release_job_gpus(conn: sqlite3.Connection, job_id: str) -> None:
        conn.execute(
            "UPDATE worker_gpus SET allocated_job_id=NULL WHERE allocated_job_id=?",
            (job_id,),
        )
        rows = conn.execute(
            "SELECT worker_id, gpu_index, shared_job_ids_json FROM worker_gpus WHERE shared_job_ids_json LIKE ?",
            (f"%{job_id}%",),
        ).fetchall()
        for r in rows:
            shared = [jid for jid in json.loads(r["shared_job_ids_json"]) if jid != job_id]
            conn.execute(
                "UPDATE worker_gpus SET shared_job_ids_json=? WHERE worker_id=? AND gpu_index=?",
                (json.dumps(shared), r["worker_id"], r["gpu_index"]),
            )

    def begin_job_launch(self, job_id: str, remote_dir: str) -> bool:
        """Record launch intent before making a request that can outlive the controller."""
        with self.transaction() as conn:
            return bool(conn.execute(
                "UPDATE jobs SET remote_job_dir=? WHERE job_id=? AND status='SYNCING' AND remote_job_dir=''",
                (remote_dir, job_id),
            ).rowcount)

    def request_job_cancel(self, job_id: str, *, force: bool = False) -> JobStatus:
        """Cancel jobs that cannot launch, or retain their reservation until reaped."""
        with self.transaction() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT status FROM jobs WHERE job_id=?", (job_id,)).fetchone()
            status = JobStatus(row["status"])
            if status == JobStatus.PENDING:
                conn.execute(
                    "UPDATE jobs SET status='CANCELLED', finished_at=?, error_message=? WHERE job_id=?",
                    (time.time(), "Cancelled by user", job_id),
                )
                self._release_job_gpus(conn, job_id)
                return JobStatus.CANCELLED
            if status in {JobStatus.RUNNING, JobStatus.SYNCING, JobStatus.CANCELLING}:
                conn.execute(
                    "UPDATE jobs SET status='CANCELLING', cancel_force=max(cancel_force, ?) WHERE job_id=?",
                    (int(force), job_id),
                )
                return JobStatus.CANCELLING
            return status

    def update_job_state(
        self,
        job_id: str,
        status: JobStatus,
        remote_pid: int | None = None,
        remote_job_dir: str | None = None,
        exit_code: int | None = None,
        error_message: str | None = None,
        *,
        expected_status: JobStatus | None = None,
    ) -> bool:
        with self.transaction() as conn:
            sets = ["status=?"]
            params: list[object] = [status.value]
            if remote_pid is not None:
                sets.append("remote_pid=?")
                params.append(remote_pid)
            if remote_job_dir is not None:
                sets.append("remote_job_dir=?")
                params.append(remote_job_dir)
            if exit_code is not None:
                sets.append("exit_code=?")
                params.append(exit_code)
            if error_message is not None:
                sets.append("error_message=?")
                params.append(error_message)
            if status.is_terminal:
                sets.append("finished_at=?")
                params.append(time.time())
            params.append(job_id)
            where = "job_id=?"
            if expected_status is not None:
                where += " AND status=?"
                params.append(expected_status.value)
            updated = conn.execute(f"UPDATE jobs SET {', '.join(sets)} WHERE {where}", params).rowcount
            if updated and status.is_terminal:
                self._release_job_gpus(conn, job_id)
            return bool(updated)

    # --- Registration Tokens ---

    def create_token(self, tok: RegistrationToken) -> None:
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO tokens (token, worker_name, labels_json, workspace_path, tunnel_port, expires_at, used)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    tok.token,
                    tok.worker_name,
                    json.dumps(tok.labels),
                    tok.workspace_path,
                    tok.tunnel_port,
                    tok.expires_at,
                    int(tok.used),
                ),
            )

    def consume_token(self, token_str: str) -> RegistrationToken | None:
        now = time.time()
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM tokens WHERE token=? AND used=0 AND expires_at > ?",
                (token_str, now),
            ).fetchone()
            if not row:
                return None
            conn.execute("UPDATE tokens SET used=1 WHERE token=?", (token_str,))
            return RegistrationToken(
                token=row["token"],
                worker_name=row["worker_name"],
                labels=json.loads(row["labels_json"]),
                workspace_path=row["workspace_path"],
                tunnel_port=row["tunnel_port"],
                expires_at=row["expires_at"],
                used=True,
            )
