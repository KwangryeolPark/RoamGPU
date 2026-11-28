---
name: roamgpu
description: Run GPU training/evaluation jobs, check cluster capacity, inspect logs, and write job-submission scripts using the RoamGPU Slurm-like scheduler (`gsubmit`, `gqueue`, `gworkers`, `glog`, `gcancel`). Use whenever the user asks to run a workload on remote GPUs, schedule experiments, monitor GPU jobs, or automate multi-job sweeps with RoamGPU.
---

# RoamGPU Job Execution & Scripting Skill

Use this skill to run GPU workloads or build automation scripts on top of **RoamGPU**.

## 1. Pre-flight Checks
Before submitting jobs, verify the controller is running and inspect available workers/GPUs:
```bash
roamgpu ctrl status
gworkers
```
If the controller is stopped, start it with:
```bash
roamgpu ctrl start --web-port 8080
```
If a worker is `OFFLINE` or not registered yet, use the `roamgpu-register-worker` skill first.

## 2. Submitting Jobs (`gsubmit`)

### Single command or script
```bash
# Run on any worker with 1 free GPU, syncing the current directory
gsubmit --gpu 1 --sync . "python train.py --seed 42"

# Submit a local .py or .sh file directly
gsubmit --gpu 1 --sync . train.py
```

### Resource & placement constraints
- `--gpu N`: Number of GPUs (default `1`; use `0` for CPU-only)
- `--vram 24G`: Minimum VRAM per GPU (`G` or `M`)
- `--gpu-model H100`: Case-insensitive GPU model substring (e.g. `A100`, `H100`, `RTX`)
- `--worker <name>`: Target a specific worker from `gworkers` (default `auto`)
- `--label <lbl>`: Require a worker label (repeatable)
- `--share-gpu`: Allow sharing an already-allocated GPU
- `--workdir <path>`: Override remote working directory (omit to use worker's default `workspace_path`)
- `--sync <dir>`: `rsync` local project to worker workspace (respects `.roamgpuignore`)
- `--dataset <local_path>:<name>`: Sync dataset only if fingerprint changed on worker
- `--name <job_name>`: Human-readable job name

## 3. Monitoring, Logs, and Cancellation
```bash
gqueue                # Active jobs (PENDING, SYNCING, RUNNING)
gqueue --all          # Include COMPLETED, FAILED, CANCELLED, LOST
glog <job-id>         # Print stdout
glog <job-id> -f      # Follow live stdout
glog <job-id> --err   # Print stderr
gcancel <job-id>      # Send SIGTERM to remote process group (--force for SIGKILL)
```

## 4. Writing Scripts Around RoamGPU
When writing bash or Python sweep scripts:
1. Capture the job ID from `gsubmit` output (`Submitted job <job_id> (...)`):
   ```bash
   JOB_ID=$(gsubmit --gpu 1 --sync . --name "seed-$SEED" "python train.py --seed $SEED" | awk '{print $3}')
   ```
2. Avoid hardcoding local user paths in `--workdir`; omit `--workdir` or use `'~/roamgpu_workspace'` so heterogeneous workers resolve `$HOME` correctly.
3. Add large checkpoints/outputs to `.roamgpuignore` before using `--sync .`.
