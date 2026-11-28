"""gworkers: Display registered GPU workers and their resource availability."""

from __future__ import annotations

import argparse
import sys

from roamgpu.cli.helpers import format_age, print_table
from roamgpu.config import ensure_runtime_dirs
from roamgpu.db import Database


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="gworkers", description="Show RoamGPU workers and GPUs.")
    p.parse_args(argv)

    base = ensure_runtime_dirs()
    db = Database(base / "controller.db")
    workers = db.list_workers()
    if not workers:
        print("No workers registered. Run 'roamgpu worker add-local' or 'roamgpu worker token'.")
        return 0

    rows = []
    for w in workers:
        total_g = len(w.gpus)
        used_g = sum(1 for g in w.gpus if g.allocated_job_id is not None or len(g.shared_job_ids) > 0)
        models = sorted({g.model for g in w.gpus})
        model_str = ", ".join(models) if models else "CPU-only"
        vram_max = max((g.vram_total_mb for g in w.gpus), default=0)
        vram_str = f"{vram_max // 1024}G" if vram_max else "-"
        labels_str = ",".join(w.labels) if w.labels else "-"
        rows.append([
            w.name,
            w.status.value,
            w.transport_type.value,
            f"{used_g}/{total_g}",
            model_str[:24],
            vram_str,
            f"{w.cpu_count}c/{w.ram_total_mb // 1024}G",
            labels_str,
            w.workspace_path or "-",
            format_age(w.last_heartbeat),
        ])
    print_table(
        ["NAME", "STATE", "TRANSPORT", "GPUS", "MODEL", "VRAM", "CPU/RAM", "LABELS", "WORKSPACE", "HEARTBEAT"],
        rows,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
