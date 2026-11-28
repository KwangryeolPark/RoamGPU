# RoamGPU

A lightweight, portable Slurm-like GPU job scheduler for researchers with access to restricted remote GPU machines (university servers, shared lab nodes, containers, temporary cloud instances) — **without requiring root access, Slurm, shared storage (NFS), or VPNs**.

## Features

- **Slurm-like CLI**: `gsubmit`, `gqueue`, `gworkers`, `glog`, `gcancel`
- **Zero-Root Remote Workers**: Works entirely in `$HOME/.roamgpu` over OpenSSH (`direct_ssh` or `reverse_ssh` for NAT/firewalled nodes)
- **No Shared Filesystem Required**: `rsync` code sync + fingerprint-based dataset deduplication + automatic remote `workspace` creation (`mkdir -p`)
- **Built-in Web GUI**: Lightweight HTTP dashboard (`roamgpu ctrl start --web-port 8080` or `roamgpu ui`) to monitor workers, GPUs, jobs, and logs
- **Pure Python 3.12 + `uv`**: Zero external runtime dependencies for the controller

## Quick Start

```bash
# Install with uv
uv sync --python 3.12

# 1. Configure default remote workspace path (created automatically on workers if missing)
uv run roamgpu config set workspace ~/roamgpu_workspace

# 2. Start controller daemon + Web UI (http://127.0.0.1:8080)
uv run roamgpu ctrl start --web-port 8080

# 3. Register workers
uv run roamgpu worker add-local --name workstation          # Optional: use controller's own GPUs
uv run roamgpu worker add-ssh user@gpu-server --name lab1   # Direct SSH worker
uv run roamgpu worker token --name nat-node                 # Reverse SSH bootstrap for NAT/firewalled nodes

# 4. Submit & manage jobs
uv run gworkers
uv run gsubmit --gpu 1 --sync . "python train.py --seed 42"
uv run gqueue
uv run glog <job-id> -f
uv run gcancel <job-id>
```

## Running Tests

```bash
uv run pytest
```
