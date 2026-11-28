# RoamGPU

A lightweight, portable Slurm-like GPU job scheduler for researchers with access to restricted remote GPU machines (university servers, shared lab nodes, containers, temporary cloud instances) — **without requiring root access, Slurm, shared storage (NFS), or VPNs**.

## Features

- **Slurm-like CLI**: `gsubmit`, `gqueue`, `gworkers`, `glog`, `gcancel`
- **Zero-Root Remote Workers**: Works entirely in `$HOME/.roamgpu` over OpenSSH (`direct_ssh`, `reverse_ssh`, or `local`)
- **NAT / Firewall Friendly**: Outbound Reverse SSH tunnel (`roamgpu-bootstrap.sh` + `roamgpu-worker.sh`) with automatic reconnect
- **No Shared Filesystem Required**: `rsync` code sync (`.roamgpuignore` support), fingerprint-based dataset deduplication, and automatic remote `workspace` creation (`mkdir -p`)
- **Built-in Web GUI**: Lightweight HTTP dashboard (`roamgpu ctrl start --web-port 8080` or `roamgpu ui`) to monitor workers, GPUs, jobs, and logs
- **Pure Python 3.12 + `uv`**: Zero external runtime dependencies

---

## Installation (Controller)

```bash
git clone <repo-url> RoamGPU
cd RoamGPU
uv sync --python 3.12 --extra dev

# Install CLI executables (roamgpu, gsubmit, gqueue, gworkers, glog, gcancel) globally
uv tool install --editable .
```

---

## Controller Setup

```bash
# Set a portable default workspace path (created automatically on workers if missing)
roamgpu config set workspace '~/roamgpu_workspace'

# Start background controller daemon + Web UI (http://127.0.0.1:8080)
roamgpu ctrl start --web-port 8080

# Check or stop controller
roamgpu ctrl status
roamgpu ctrl stop
```

---

## Connecting Workers

### Option 1: Local Controller GPUs (`local`)
```bash
roamgpu worker add-local --name local
```

### Option 2: Direct SSH Worker (`direct_ssh`)
Supports `~/.ssh/config` aliases (`Host`, `User`, `Port`, `IdentityFile`, `ProxyJump`).
```bash
# Ensure passwordless SSH works first
ssh -o BatchMode=yes gpu-host "nvidia-smi"

# Register using ~/.ssh/config alias or user@host
roamgpu worker add-ssh gpu-host --workspace '~/roamgpu_workspace'
# Or explicitly:
roamgpu worker add-ssh user@1.2.3.4 --port 2222 --key ~/.ssh/mykey.pem --name gpu1 --workspace '~/roamgpu_workspace'
```

### Option 3: NAT / Firewalled Worker via Reverse SSH (`reverse_ssh`)
1. **On the controller**, generate a registration token:
   ```bash
   roamgpu worker token --name nat-gpu-1 --controller-host <CONTROLLER_IP_OR_DOMAIN> --workspace '~/roamgpu_workspace'
   ```
2. **On the remote worker**, ensure passwordless SSH works in both directions:
   - Remote worker's public key in controller's `~/.ssh/authorized_keys` (`ssh-copy-id user@controller`)
   - Controller's public key in remote worker's `~/.ssh/authorized_keys` (note: some containers use custom `sshd` configs like `AuthorizedKeysFile /root/.ssh/authorized_keys.<custom>` and `PubkeyAuthentication yes`)
3. **Copy & run** `scripts/roamgpu-bootstrap.sh` and `scripts/roamgpu-worker.sh` on the remote worker:
   ```bash
   scp user@controller:/path/to/RoamGPU/scripts/roamgpu-bootstrap.sh ~/
   scp user@controller:/path/to/RoamGPU/scripts/roamgpu-worker.sh ~/
   bash ~/roamgpu-bootstrap.sh --controller user@<CONTROLLER_IP_OR_DOMAIN> --token <TOKEN>
   ```
   - Use `--local-ssh-port <port>` if the worker's `sshd` is not on port 22.
   - Use `--ctrl-port <port>` if the controller's `sshd` is not on port 22.
4. **Reconnecting after worker reboot** (when `$HOME/.roamgpu` persists):
   ```bash
   setsid bash ~/.roamgpu/roamgpu-worker.sh > ~/.roamgpu/worker.log 2>&1 < /dev/null &
   ```

### Managing Workers
```bash
gworkers                        # List workers, GPUs, VRAM, CPU/RAM, heartbeat
roamgpu worker drain <name>     # Stop scheduling new jobs to worker
roamgpu worker undrain <name>   # Resume scheduling
roamgpu worker remove <name>    # Remove disposable worker
```

---

## Submitting & Managing Jobs

```bash
# Submit to any available GPU
gsubmit --gpu 1 --sync . "python train.py --seed 42"

# Submit a script file directly with resource constraints
gsubmit --gpu 2 --vram 40G --gpu-model H100 --sync . train.sh

# Target a specific worker or label, and sync a dataset (skipped if already cached)
gsubmit --worker gpu1 --gpu 1 --sync . --dataset /data/imagenet:imagenet "python train.py"

# Allow sharing an already-allocated GPU
gsubmit --gpu 1 --share-gpu "python eval.py"

# Monitor queue, logs, and cancel
gqueue              # Active jobs
gqueue --all        # Include completed/failed/cancelled jobs
glog <job-id>       # Print stdout
glog <job-id> -f    # Follow live stdout
glog <job-id> --err # Print stderr
gcancel <job-id>    # Terminate remote process group (SIGTERM; add --force for SIGKILL)
```

### Ignoring Files During `--sync`
Create a `.roamgpuignore` file in your project root (same syntax as `.gitignore`) to exclude checkpoints, logs, or large artifacts. Default excludes: `.git`, `.venv`, `__pycache__`, `*.pyc`, `.roamgpu`, `.pytest_cache`.

---

## Web Monitoring UI

When started with `roamgpu ctrl start --web-port 8080` (or standalone `roamgpu ui --port 8080`), open `http://127.0.0.1:8080` (or via SSH port forwarding) to view:
- Cluster overview (online workers, GPUs in use, running/pending jobs)
- Per-worker GPU slots, VRAM, CPU/RAM, and workspace paths
- Job queue and clickable live/cached log viewer

---

## Running Tests

```bash
uv run pytest -v
```

---

## Agent Skills (Codex, Claude, Gemini / Antigravity)

RoamGPU includes two agent skills under `skills/`:
- `roamgpu` — run GPU jobs, inspect logs, and write automation/sweep scripts
- `roamgpu-register-worker` — interactively register Direct SSH, Reverse SSH, or local GPU workers

Install/symlink both skills into `~/.gemini/skills`, `~/.claude/skills`, and `~/.codex/skills` with one command:

```bash
bash scripts/install-skills.sh
```

