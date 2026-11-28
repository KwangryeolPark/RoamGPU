"""roamgpu: Controller, worker, and configuration management CLI."""

from __future__ import annotations

import argparse
import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import time
import uuid

from roamgpu.config import ensure_runtime_dirs, load_config, save_config
from roamgpu.daemon import is_daemon_running, run_daemon, run_once
from roamgpu.db import Database
from roamgpu.models import RegistrationToken, TransportType, Worker, WorkerStatus
from roamgpu.probe import probe_worker


def _cmd_config(args: argparse.Namespace) -> int:
    base = ensure_runtime_dirs()
    cfg = load_config(base)
    if args.config_action == "show":
        print(json.dumps(cfg.__dict__, indent=2))
        return 0
    if args.config_action == "set":
        if not hasattr(cfg, args.key):
            print(f"Unknown config key: {args.key}", file=sys.stderr)
            return 1
        current = getattr(cfg, args.key)
        val: object = args.value
        if isinstance(current, int):
            val = int(args.value)
        elif isinstance(current, float):
            val = float(args.value)
        setattr(cfg, args.key, val)
        save_config(cfg, base)
        print(f"Set {args.key} = {val}")
        return 0
    return 1


def _cmd_ctrl(args: argparse.Namespace) -> int:
    base = ensure_runtime_dirs()
    cfg = load_config(base)
    if args.ctrl_action == "status":
        pid = is_daemon_running(base)
        print(f"Controller is RUNNING (pid={pid})" if pid else "Controller is STOPPED")
        return 0
    if args.ctrl_action == "stop":
        pid = is_daemon_running(base)
        if not pid:
            print("Controller is not running.")
            return 0
        os.kill(pid, signal.SIGTERM)
        print(f"Sent SIGTERM to controller (pid={pid})")
        return 0
    if args.ctrl_action == "run-once":
        db = Database(base / "controller.db")
        run_once(db, home=base)
        return 0
    if args.ctrl_action == "start":
        pid = is_daemon_running(base)
        if pid:
            print(f"Controller already running (pid={pid})")
            return 0
        web_port = args.web_port if args.web_port is not None else cfg.web_port
        if args.foreground:
            run_daemon(home=base, web_port=web_port if web_port > 0 else None, web_host=args.web_host)
            return 0
        log_path = base / "ctrl.log"
        cmd = [sys.executable, "-m", "roamgpu.cli.main", "ctrl", "start", "--foreground"]
        if args.web_port is not None:
            cmd.extend(["--web-port", str(args.web_port)])
        if args.web_host:
            cmd.extend(["--web-host", args.web_host])
        with open(log_path, "ab") as lf:
            proc = subprocess.Popen(
                cmd,
                stdout=lf,
                stderr=lf,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
        print(f"Controller started in background (pid={proc.pid}, web=http://{args.web_host or cfg.web_host}:{web_port})")
        return 0
    return 1


def _cmd_worker(args: argparse.Namespace) -> int:
    base = ensure_runtime_dirs()
    cfg = load_config(base)
    db = Database(base / "controller.db")

    if args.worker_action == "add-local":
        name = args.name or socket.gethostname()
        w = Worker(
            worker_id=uuid.uuid4().hex[:12],
            name=name,
            transport_type=TransportType.LOCAL,
            status=WorkerStatus.REGISTERED,
            labels=args.label,
            workspace_path=args.workspace or cfg.workspace,
        )
        db.upsert_worker(w)
        ok = probe_worker(db, w, home=base)
        print(f"Registered local worker '{name}' ({'ONLINE' if ok else 'PROBE FAILED'})")
        return 0 if ok else 1

    if args.worker_action == "add-ssh":
        user_host = args.target
        if "@" in user_host:
            ssh_user, ssh_host = user_host.split("@", 1)
        else:
            ssh_user, ssh_host = "", user_host
        name = args.name or ssh_host
        w = Worker(
            worker_id=uuid.uuid4().hex[:12],
            name=name,
            transport_type=TransportType.DIRECT_SSH,
            status=WorkerStatus.REGISTERED,
            ssh_host=ssh_host,
            ssh_port=args.port,
            ssh_user=ssh_user,
            ssh_key_path=args.key or "",
            labels=args.label,
            workspace_path=args.workspace or cfg.workspace,
        )
        db.upsert_worker(w)
        ok = probe_worker(db, w, home=base)
        print(f"Registered SSH worker '{name}' ({'ONLINE' if ok else 'PROBE FAILED'})")
        return 0 if ok else 1

    if args.worker_action == "token":
        tok_str = secrets.token_urlsafe(16)
        port = db.next_free_tunnel_port(cfg.tunnel_port_start, cfg.tunnel_port_end)
        tok = RegistrationToken(
            token=tok_str,
            worker_name=args.name or f"worker-{secrets.token_hex(3)}",
            labels=args.label,
            workspace_path=args.workspace or cfg.workspace,
            tunnel_port=port,
            expires_at=time.time() + args.ttl,
        )
        db.create_token(tok)
        ctrl_user = os.environ.get("USER", "user")
        ctrl_host = args.controller_host or socket.gethostname()
        print(f"Token: {tok_str} (expires in {args.ttl}s, tunnel port {port})")
        print("Run on remote GPU worker:")
        print(f"  bash roamgpu-bootstrap.sh --controller {ctrl_user}@{ctrl_host} --token {tok_str}")
        return 0

    if args.worker_action == "register":
        tok = db.consume_token(args.token)
        if not tok:
            print("ERROR: Invalid or expired token.", file=sys.stderr)
            return 1
        w = db.get_worker(args.worker_id) or Worker(
            worker_id=args.worker_id,
            name=tok.worker_name,
            transport_type=TransportType.REVERSE_SSH,
            status=WorkerStatus.REGISTERED,
            ssh_host="127.0.0.1",
            ssh_user=args.ssh_user,
            tunnel_port=tok.tunnel_port,
            labels=tok.labels,
            workspace_path=tok.workspace_path,
        )
        w.transport_type = TransportType.REVERSE_SSH
        w.tunnel_port = tok.tunnel_port
        w.ssh_user = args.ssh_user
        w.status = WorkerStatus.REGISTERED
        db.upsert_worker(w)
        print(json.dumps({"worker_id": w.worker_id, "name": w.name, "tunnel_port": w.tunnel_port}))
        return 0

    if args.worker_action == "drain":
        w = db.get_worker(args.target)
        if not w:
            print(f"Worker not found: {args.target}", file=sys.stderr)
            return 1
        db.update_worker_status(w.worker_id, WorkerStatus.DRAINING)
        print(f"Worker '{w.name}' set to DRAINING")
        return 0

    if args.worker_action == "undrain":
        w = db.get_worker(args.target)
        if not w:
            print(f"Worker not found: {args.target}", file=sys.stderr)
            return 1
        db.update_worker_status(w.worker_id, WorkerStatus.ONLINE)
        print(f"Worker '{w.name}' set to ONLINE")
        return 0

    if args.worker_action == "remove":
        if db.delete_worker(args.target):
            print(f"Removed worker '{args.target}'")
            return 0
        print(f"Worker not found: {args.target}", file=sys.stderr)
        return 1

    return 1


def _cmd_ui(args: argparse.Namespace) -> int:
    from roamgpu.web import run_web_server

    base = ensure_runtime_dirs()
    cfg = load_config(base)
    host = args.host or cfg.web_host
    port = args.port or cfg.web_port
    print(f"Starting RoamGPU Web UI on http://{host}:{port}")
    run_web_server(db_path=base / "controller.db", home=base, host=host, port=port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="roamgpu", description="RoamGPU controller & worker CLI.")
    sub = p.add_subparsers(dest="group", required=True)

    # config
    p_cfg = sub.add_parser("config", help="Manage controller configuration")
    sub_cfg = p_cfg.add_subparsers(dest="config_action", required=True)
    sub_cfg.add_parser("show", help="Show current configuration")
    p_cfg_set = sub_cfg.add_parser("set", help="Set a configuration value")
    p_cfg_set.add_argument("key", help="Config key (e.g. workspace, web_port)")
    p_cfg_set.add_argument("value", help="New value")

    # ctrl
    p_ctrl = sub.add_parser("ctrl", help="Manage controller daemon")
    sub_ctrl = p_ctrl.add_subparsers(dest="ctrl_action", required=True)
    p_start = sub_ctrl.add_parser("start", help="Start controller daemon")
    p_start.add_argument("--foreground", action="store_true", help="Run in foreground")
    p_start.add_argument("--web-port", type=int, default=None, help="Web UI port (0 to disable)")
    p_start.add_argument("--web-host", type=str, default=None, help="Web UI bind host")
    sub_ctrl.add_parser("stop", help="Stop controller daemon")
    sub_ctrl.add_parser("status", help="Show controller daemon status")
    sub_ctrl.add_parser("run-once", help="Run a single scheduler/monitor cycle")

    # worker
    p_wrk = sub.add_parser("worker", help="Manage compute workers")
    sub_wrk = p_wrk.add_subparsers(dest="worker_action", required=True)

    p_loc = sub_wrk.add_parser("add-local", help="Register controller machine as a local worker")
    p_loc.add_argument("--name", default="", help="Worker alias")
    p_loc.add_argument("--workspace", default="", help="Workspace path")
    p_loc.add_argument("--label", action="append", default=[], help="Worker label")

    p_ssh = sub_wrk.add_parser("add-ssh", help="Register a direct-SSH worker")
    p_ssh.add_argument("target", help="user@host")
    p_ssh.add_argument("--port", type=int, default=22)
    p_ssh.add_argument("--key", default="", help="SSH private key path")
    p_ssh.add_argument("--name", default="", help="Worker alias")
    p_ssh.add_argument("--workspace", default="", help="Workspace path")
    p_ssh.add_argument("--label", action="append", default=[], help="Worker label")

    p_tok = sub_wrk.add_parser("token", help="Generate bootstrap token for Reverse SSH worker")
    p_tok.add_argument("--name", default="", help="Worker alias")
    p_tok.add_argument("--workspace", default="", help="Workspace path")
    p_tok.add_argument("--label", action="append", default=[], help="Worker label")
    p_tok.add_argument("--ttl", type=int, default=3600, help="Token TTL in seconds")
    p_tok.add_argument("--controller-host", default="", help="Controller hostname/IP for worker")

    p_reg = sub_wrk.add_parser("register", help="Internal: consume token during bootstrap")
    p_reg.add_argument("--token", required=True)
    p_reg.add_argument("--worker-id", required=True)
    p_reg.add_argument("--ssh-user", required=True)

    p_dr = sub_wrk.add_parser("drain", help="Drain worker (stop new jobs)")
    p_dr.add_argument("target")
    p_udr = sub_wrk.add_parser("undrain", help="Undrain worker")
    p_udr.add_argument("target")
    p_rm = sub_wrk.add_parser("remove", help="Remove worker")
    p_rm.add_argument("target")

    # ui
    p_ui = sub.add_parser("ui", help="Run standalone Web UI server")
    p_ui.add_argument("--host", default="", help="Bind host (default from config)")
    p_ui.add_argument("--port", type=int, default=0, help="Port (default from config)")

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.group == "config":
        return _cmd_config(args)
    if args.group == "ctrl":
        return _cmd_ctrl(args)
    if args.group == "worker":
        return _cmd_worker(args)
    if args.group == "ui":
        return _cmd_ui(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
