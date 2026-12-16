"""Data/code synchronization over SSH/Local transport without shared storage."""

from __future__ import annotations

import hashlib
import json
import shlex
from pathlib import Path

from roamgpu.transport import Transport

DATASET_ROOT = "~/.roamgpu/datasets"
DEFAULT_EXCLUDES = [".git", ".venv", "__pycache__", "*.pyc", ".roamgpu", ".pytest_cache"]


def read_ignore_patterns(src_dir: Path) -> list[str]:
    """Read optional .roamgpuignore patterns from source directory."""
    patterns = list(DEFAULT_EXCLUDES)
    ignore_file = src_dir / ".roamgpuignore"
    if ignore_file.exists():
        for line in ignore_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                patterns.append(line)
    return patterns


def ensure_remote_workspace(transport: Transport, workspace_path: str) -> str:
    """Ensure the target workspace exists on the worker and return its resolved path."""
    res = transport.ensure_dir(workspace_path)
    if res.returncode != 0:
        raise RuntimeError(f"Failed to create workspace '{workspace_path}': {res.stderr.strip()}")
    resolved = res.stdout.strip().splitlines()[-1] if res.stdout.strip() else workspace_path
    return resolved


def sync_code(transport: Transport, local_src: str, remote_workspace: str) -> None:
    """Rsync local project directory to the worker workspace."""
    src_path = Path(local_src).expanduser().resolve()
    if not src_path.is_dir():
        raise FileNotFoundError(f"Sync source directory does not exist: {src_path}")
    excludes = read_ignore_patterns(src_path)
    res = transport.rsync_push(str(src_path), remote_workspace, excludes=excludes)
    if res.returncode != 0:
        raise RuntimeError(f"Code rsync failed: {res.stderr.strip()}")


def compute_dataset_fingerprint(dataset_path: Path) -> tuple[str, int, int]:
    """Compute a fast content fingerprint from relative file paths, sizes, and mtimes."""
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset path does not exist: {dataset_path}")
    hasher = hashlib.sha256()
    file_count = 0
    total_bytes = 0
    if dataset_path.is_file():
        st = dataset_path.stat()
        hasher.update(f"{dataset_path.name}:{st.st_size}:{int(st.st_mtime)}\n".encode())
        return hasher.hexdigest()[:24], 1, st.st_size

    for p in sorted(dataset_path.rglob("*")):
        if p.is_file():
            st = p.stat()
            rel = p.relative_to(dataset_path).as_posix()
            hasher.update(f"{rel}:{st.st_size}:{int(st.st_mtime)}\n".encode())
            file_count += 1
            total_bytes += st.st_size
    return hasher.hexdigest()[:24], file_count, total_bytes


def dataset_destination(dataset_spec: str) -> tuple[Path, str]:
    """Return the local dataset and its configured remote directory."""
    local_raw, separator, name = dataset_spec.partition(":")
    local_path = Path(local_raw).expanduser().resolve()
    return local_path, f"{DATASET_ROOT}/{name if separator else local_path.name}"


def sync_dataset(transport: Transport, dataset_spec: str, *, resolved_dir: str | None = None) -> str:
    """Sync a dataset (<local_path>:<remote_name>) only if fingerprint differs on worker."""
    local_path, remote_dir = dataset_destination(dataset_spec)
    target = resolved_dir or ensure_remote_workspace(transport, remote_dir)
    fingerprint, file_count, total_bytes = compute_dataset_fingerprint(local_path)
    manifest_path = shlex.quote(f"{target}/.roamgpu_manifest.json")

    check_res = transport.exec(f"cat {manifest_path} 2>/dev/null || true", timeout=15)
    if check_res.returncode == 0 and check_res.stdout.strip():
        try:
            remote_manifest = json.loads(check_res.stdout.strip())
            if remote_manifest.get("fingerprint") == fingerprint:
                return remote_dir
        except json.JSONDecodeError:
            pass

    res = transport.rsync_push(str(local_path), target)
    if res.returncode != 0:
        raise RuntimeError(f"Dataset rsync failed: {res.stderr.strip()}")

    manifest_json = json.dumps(
        {
            "name": remote_dir.removeprefix(f"{DATASET_ROOT}/"),
            "fingerprint": fingerprint,
            "file_count": file_count,
            "total_bytes": total_bytes,
        }
    )
    write_res = transport.exec(
        f"printf '%s\\n' {shlex.quote(manifest_json)} > {manifest_path}",
        timeout=15,
    )
    if write_res.returncode != 0:
        raise RuntimeError(f"Failed to write dataset manifest: {write_res.stderr.strip()}")
    return remote_dir
