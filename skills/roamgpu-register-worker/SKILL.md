---
name: roamgpu-register-worker
description: Interactively register a new GPU server (Direct SSH, Reverse SSH, or local) into RoamGPU, update ~/.ssh/config if needed, verify GPU execution with a test job, and repeat for additional servers. Use when the user wants to add, connect, or register a new GPU worker or server to RoamGPU.
---

# RoamGPU Worker Registration Skill

Follow this **4-step interactive procedure** whenever the user wants to register a GPU server as a RoamGPU worker. Do not skip steps.

## Step 1: Ask Connection Type
Ask the user which connection method applies to the new server:
1. **Direct SSH (`direct_ssh`)**: The controller machine can `ssh` directly to the GPU server (including via `ProxyJump` in `~/.ssh/config`).
2. **Reverse SSH (`reverse_ssh`)**: The GPU server is behind NAT/firewall or has a changing IP/port, and will initiate an outbound `ssh -R` tunnel to the controller.
3. **Local (`local`)**: Register the controller machine itself as a GPU worker.

## Step 2: Check Existing Registration & Collect Info
1. Check if the worker or host alias is already registered:
   ```bash
   gworkers
   cat ~/.ssh/config 2>/dev/null
   ```
2. If **already registered and `ONLINE`**, inform the user and jump to Step 3 (or ask if they want to replace/remove it first with `roamgpu worker remove <name>`).
3. If **not registered**, ask the user for the missing details:
   - **For Direct SSH**:
     - Alias / worker name (e.g., `HPC`, `gpu1`)
     - Hostname / IP, username, SSH port (default `22`), private key path (e.g., `~/.ssh/key.pem`), optional `ProxyJump`
     - Workspace path (default `'~/roamgpu_workspace'`)
     - Ensure private key has `chmod 600`, add the `Host <alias>` block to `~/.ssh/config` if not present, verify passwordless access with `ssh -o BatchMode=yes <alias> "nvidia-smi"`, and register:
       ```bash
       roamgpu worker add-ssh <alias> --workspace '~/roamgpu_workspace'
       ```
   - **For Reverse SSH**:
     - Worker name (e.g., `lab-gpu-1`) and controller's reachable IP/domain
     - Workspace path (default `'~/roamgpu_workspace'`)
     - Generate a token on the controller:
       ```bash
       roamgpu worker token --name <name> --controller-host <controller_ip> --workspace '~/roamgpu_workspace'
       ```
     - Provide the exact remote commands to copy `scripts/roamgpu-bootstrap.sh` & `scripts/roamgpu-worker.sh`, set up SSH keys (noting custom container `sshd` configs such as `AuthorizedKeysFile` / `PubkeyAuthentication yes` if applicable), and run `roamgpu-bootstrap.sh`.
   - **For Local**:
     ```bash
     roamgpu worker add-local --name local --workspace '~/roamgpu_workspace'
     ```

## Step 3: Provide & Run Test Code
After registration, verify the worker appears as `ONLINE` in `gworkers` and provide (or run) a GPU test job:
```bash
gworkers
gsubmit --worker <name> --gpu 1 --name test-<name> "hostname && echo CUDA_VISIBLE_DEVICES=\$CUDA_VISIBLE_DEVICES && nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader"
gqueue --all
glog <job-id>
```

## Step 4: Ask If More Servers Remain
Explicitly ask the user:
> "추가로 등록할 GPU 서버가 더 있나요?" (Do you have another GPU server to register?)

If yes, return to **Step 1** for the next server.
