"""Transport abstraction (Local, Direct SSH, Reverse SSH) with ControlMaster."""

from __future__ import annotations

import os
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from roamgpu.config import get_roamgpu_home
from roamgpu.models import TransportType, Worker

RSYNC_TIMEOUT_SECONDS = 60 * 60


@dataclass
class ExecResult:
    """Result of executing a command on a worker."""

    returncode: int
    stdout: str
    stderr: str


class Transport(Protocol):
    """Abstract interface for executing commands and transferring files to a worker."""

    def exec(self, command: str, timeout: int = 30) -> ExecResult: ...

    def ensure_dir(self, remote_path: str) -> ExecResult: ...

    def rsync_push(self, local_dir: str, remote_dir: str, excludes: list[str] | None = None) -> ExecResult: ...

    def rsync_pull(self, remote_path: str, local_path: str) -> ExecResult: ...


class LocalTransport:
    """Execute commands directly on the controller machine."""

    def exec(self, command: str, timeout: int = 30) -> ExecResult:
        proc = subprocess.run(
            ["bash", "-lc", command],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return ExecResult(proc.returncode, proc.stdout, proc.stderr)

    def ensure_dir(self, remote_path: str) -> ExecResult:
        expanded = os.path.expanduser(remote_path)
        Path(expanded).mkdir(parents=True, exist_ok=True)
        return ExecResult(0, str(Path(expanded).resolve()), "")

    def rsync_push(self, local_dir: str, remote_dir: str, excludes: list[str] | None = None) -> ExecResult:
        src = str(Path(local_dir).expanduser().resolve()) + "/"
        dst = os.path.expanduser(remote_dir).rstrip("/") + "/"
        Path(dst).mkdir(parents=True, exist_ok=True)
        cmd = ["rsync", "-az", "--delete"]
        for ex in excludes or []:
            cmd.extend(["--exclude", ex])
        cmd.extend([src, dst])
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=RSYNC_TIMEOUT_SECONDS)
        return ExecResult(proc.returncode, proc.stdout, proc.stderr)

    def rsync_pull(self, remote_path: str, local_path: str) -> ExecResult:
        src = os.path.expanduser(remote_path)
        dst = str(Path(local_path).expanduser())
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        cmd = ["rsync", "-az", src, dst]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=RSYNC_TIMEOUT_SECONDS)
        return ExecResult(proc.returncode, proc.stdout, proc.stderr)


class SSHTransport:
    """Execute commands and rsync over OpenSSH (direct or reverse tunnel) with ControlMaster."""

    def __init__(self, worker: Worker, home: Path | None = None) -> None:
        self.worker = worker
        self.home = home or get_roamgpu_home()
        self.control_path = self.home / "ssh" / f"cm_{worker.worker_id}"
        self.control_path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def host(self) -> str:
        if self.worker.transport_type == TransportType.REVERSE_SSH:
            return "127.0.0.1"
        return self.worker.ssh_host

    @property
    def port(self) -> int:
        if self.worker.transport_type == TransportType.REVERSE_SSH and self.worker.tunnel_port:
            return self.worker.tunnel_port
        return self.worker.ssh_port or 22

    @property
    def target(self) -> str:
        if self.worker.ssh_user:
            return f"{self.worker.ssh_user}@{self.host}"
        return self.host

    def _ssh_base_args(self) -> list[str]:
        args = ["ssh"]
        if self.worker.transport_type == TransportType.REVERSE_SSH or self.port != 22:
            args.extend(["-p", str(self.port)])
        args.extend([
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=accept-new",
            "-o",
            "ConnectTimeout=10",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=3",
            "-o",
            "ControlMaster=auto",
            "-o",
            f"ControlPath={self.control_path}",
            "-o",
            "ControlPersist=120",
        ])
        if self.worker.ssh_key_path:
            args.extend(["-i", os.path.expanduser(self.worker.ssh_key_path)])
        return args

    def ssh_cmd_string(self) -> str:
        return " ".join(shlex.quote(a) for a in self._ssh_base_args())

    def exec(self, command: str, timeout: int = 30) -> ExecResult:
        cmd = [*self._ssh_base_args(), self.target, f"bash -lc {shlex.quote(command)}"]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
            return ExecResult(proc.returncode, proc.stdout, proc.stderr)
        except subprocess.TimeoutExpired as exc:
            return ExecResult(124, exc.stdout or "", f"SSH command timed out after {timeout}s")

    def ensure_dir(self, remote_path: str) -> ExecResult:
        # Expand leading ~/ safely on remote shell while quoting the rest.
        if remote_path.startswith("~/"):
            expr = f'"$HOME"/{shlex.quote(remote_path[2:])}'
        elif remote_path == "~":
            expr = '"$HOME"'
        else:
            expr = shlex.quote(remote_path)
        return self.exec(f"mkdir -p -- {expr} && cd -- {expr} && pwd -P", timeout=20)

    def rsync_push(self, local_dir: str, remote_dir: str, excludes: list[str] | None = None) -> ExecResult:
        self.ensure_dir(remote_dir)
        src = str(Path(local_dir).expanduser().resolve()) + "/"
        dst = f"{self.target}:{remote_dir.rstrip('/')}/"
        cmd = ["rsync", "-az", "--delete", "-e", self.ssh_cmd_string()]
        for ex in excludes or []:
            cmd.extend(["--exclude", ex])
        cmd.extend([src, dst])
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=RSYNC_TIMEOUT_SECONDS)
        return ExecResult(proc.returncode, proc.stdout, proc.stderr)

    def rsync_pull(self, remote_path: str, local_path: str) -> ExecResult:
        Path(local_path).expanduser().parent.mkdir(parents=True, exist_ok=True)
        cmd = ["rsync", "-az", "-e", self.ssh_cmd_string(), f"{self.target}:{remote_path}", local_path]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=RSYNC_TIMEOUT_SECONDS)
        return ExecResult(proc.returncode, proc.stdout, proc.stderr)


def get_transport(worker: Worker, home: Path | None = None) -> Transport:
    """Factory returning the appropriate Transport for a worker."""
    if worker.transport_type == TransportType.LOCAL:
        return LocalTransport()
    return SSHTransport(worker, home=home)
