"""gsubmit: Submit a GPU job to RoamGPU."""

from __future__ import annotations

import argparse
import sys
import uuid
from pathlib import Path

from roamgpu.cli.helpers import parse_memory_mb
from roamgpu.config import ensure_runtime_dirs, load_config
from roamgpu.db import Database
from roamgpu.models import Job, JobStatus


def _resolve_command(cmd_parts: list[str]) -> str:
    """Support passing either a shell command string or a local script file (.py/.sh)."""
    raw = " ".join(cmd_parts).strip()
    if len(cmd_parts) == 1:
        p = Path(cmd_parts[0])
        if p.is_file():
            if p.suffix == ".py":
                return f"python3 {p.as_posix()}"
            if p.suffix == ".sh":
                return f"bash {p.as_posix()}"
    return raw


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="gsubmit",
        description="Submit a GPU job to RoamGPU (Slurm-like sbatch).",
    )
    p.add_argument("--gpu", type=int, default=1, help="Number of GPUs required (default: 1)")
    p.add_argument("--vram", type=str, default="0", help="Minimum VRAM per GPU (e.g. 16G, 24G)")
    p.add_argument("--gpu-model", type=str, default="", help="GPU model substring (e.g. A100, RTX)")
    p.add_argument("--cpu", type=int, default=0, help="Minimum CPU cores")
    p.add_argument("--ram", type=str, default="0", help="Minimum free RAM (e.g. 16G)")
    p.add_argument("--worker", type=str, default="auto", help="Target worker name/ID or 'auto'")
    p.add_argument("--label", action="append", default=[], help="Required worker label (repeatable)")
    p.add_argument("--workdir", type=str, default="", help="Working directory on worker")
    p.add_argument("--sync", type=str, default="", help="Local directory to rsync to worker workspace")
    p.add_argument("--dataset", type=str, default="", help="Dataset sync spec <local_path>:<name>")
    p.add_argument("--share-gpu", action="store_true", help="Allow sharing GPU with other jobs")
    p.add_argument("--name", type=str, default="", help="Optional job name")
    p.add_argument("command", nargs=argparse.REMAINDER, help="Command or script to execute")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.error("A command or script file is required.")

    base = ensure_runtime_dirs()
    cfg = load_config(base)
    db = Database(base / "controller.db")

    cmd_str = _resolve_command(args.command)
    job_id = uuid.uuid4().hex[:8]
    job_name = args.name or f"job-{job_id}"
    vram_mb = parse_memory_mb(args.vram) if args.vram != "0" else 0
    ram_mb = parse_memory_mb(args.ram) if args.ram != "0" else 0

    job = Job(
        job_id=job_id,
        name=job_name,
        command=cmd_str,
        status=JobStatus.PENDING,
        req_gpus=args.gpu,
        req_vram_mb=vram_mb,
        req_gpu_model=args.gpu_model,
        req_cpu=args.cpu,
        req_ram_mb=ram_mb,
        req_labels=args.label,
        preferred_worker=args.worker,
        share_gpu=args.share_gpu,
        workdir=args.workdir or cfg.workspace,
        sync_src=args.sync,
        dataset_spec=args.dataset,
    )
    db.create_job(job)
    print(f"Submitted job {job_id} ({job_name})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
