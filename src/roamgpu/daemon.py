"""Controller background daemon managing scheduling, monitoring, and optional Web UI."""

from __future__ import annotations

import logging
import os
import signal
import sys
import threading
import time
from pathlib import Path

from roamgpu.config import ensure_runtime_dirs, get_roamgpu_home, load_config
from roamgpu.db import Database
from roamgpu.monitor import check_worker_health, poll_running_jobs, recover_interrupted_dispatches
from roamgpu.scheduler import JobDispatcher, schedule_pending_jobs

logger = logging.getLogger("roamgpu.daemon")


def run_once(db: Database, home: Path | None = None) -> None:
    """Execute one cycle of health check, job polling, and scheduling."""
    cfg = load_config(home)
    check_worker_health(db, cfg, home=home)
    poll_running_jobs(db, home=home)
    dispatcher = JobDispatcher(db, cfg, home=home)
    try:
        schedule_pending_jobs(db, dispatcher)
    finally:
        dispatcher.close()


def run_daemon(
    home: Path | None = None,
    web_port: int | None = None,
    web_host: str | None = None,
) -> None:
    """Run the controller foreground loop until SIGINT/SIGTERM."""
    base = ensure_runtime_dirs(home)
    cfg = load_config(base)
    db = Database(base / "controller.db")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    pid_file = base / "ctrl.pid"
    pid_file.write_text(str(os.getpid()), encoding="utf-8")

    stop_event = threading.Event()

    def _handle_sig(signum: int, _frame: object) -> None:
        logger.info("Received signal %d, shutting down controller...", signum)
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    if web_port is not None:
        from roamgpu.web import start_web_server_thread

        host = web_host or cfg.web_host
        start_web_server_thread(db_path=base / "controller.db", home=base, host=host, port=web_port)
        logger.info("Web UI listening on http://%s:%d", host, web_port)

    dispatcher = JobDispatcher(db, cfg, home=base)
    last_monitor = 0.0
    logger.info("RoamGPU controller started (home=%s)", base)
    try:
        while not stop_event.is_set():
            now = time.time()
            try:
                if now - last_monitor >= cfg.monitor_interval_sec:
                    check_worker_health(db, cfg, home=base)
                    recover_interrupted_dispatches(db, dispatcher.dispatching_job_ids(), home=base)
                    poll_running_jobs(db, home=base)
                    last_monitor = now
                if not stop_event.is_set():
                    schedule_pending_jobs(db, dispatcher)
            except Exception:
                logger.exception("Error in controller loop")
            stop_event.wait(cfg.scheduler_interval_sec)
    finally:
        dispatcher.close()
        if pid_file.exists():
            pid_file.unlink()
        logger.info("RoamGPU controller stopped.")


def is_daemon_running(home: Path | None = None) -> int | None:
    """Return controller PID if running, else None."""
    base = home or get_roamgpu_home()
    pid_file = base / "ctrl.pid"
    if not pid_file.exists():
        return None
    try:
        pid = int(pid_file.read_text(encoding="utf-8").strip())
        os.kill(pid, 0)
        return pid
    except (ValueError, OSError):
        return None
