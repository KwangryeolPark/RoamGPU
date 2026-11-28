#!/usr/bin/env bash
# Bootstrap a user-accessible remote GPU machine as a disposable RoamGPU worker.
# Usage: bash roamgpu-bootstrap.sh --controller user@ctrl_host --token <TOKEN> [--ssh-port 22] [--local-ssh-port 22]
set -euo pipefail

CONTROLLER=""
TOKEN=""
CTRL_PORT="22"
LOCAL_SSH_PORT="22"

while [ $# -gt 0 ]; do
    case "$1" in
        --controller) CONTROLLER="$2"; shift 2 ;;
        --token) TOKEN="$2"; shift 2 ;;
        --ctrl-port) CTRL_PORT="$2"; shift 2 ;;
        --local-ssh-port) LOCAL_SSH_PORT="$2"; shift 2 ;;
        *) echo "Unknown argument: $1" >&2; exit 1 ;;
    esac
done

if [ -z "$CONTROLLER" ] || [ -z "$TOKEN" ]; then
    echo "Usage: $0 --controller user@host --token <TOKEN> [--ctrl-port 22] [--local-ssh-port 22]" >&2
    exit 1
fi

ROAM_DIR="$HOME/.roamgpu"
mkdir -p "$ROAM_DIR/jobs" "$ROAM_DIR/datasets"

if [ ! -f "$ROAM_DIR/worker_id" ]; then
    if [ -r /proc/sys/kernel/random/uuid ]; then
        cat /proc/sys/kernel/random/uuid | tr -d '-' | cut -c1-12 > "$ROAM_DIR/worker_id"
    else
        date +%s%N | sha256sum | cut -c1-12 > "$ROAM_DIR/worker_id"
    fi
fi
WORKER_ID=$(cat "$ROAM_DIR/worker_id")
SSH_USER=$(whoami)

echo "[roamgpu] Registering worker_id=$WORKER_ID with $CONTROLLER..."
REG_JSON=$(ssh -p "$CTRL_PORT" -o StrictHostKeyChecking=accept-new "$CONTROLLER" \
    "export PATH=\"\$HOME/.local/bin:\$PATH\"; roamgpu worker register --token '$TOKEN' --worker-id '$WORKER_ID' --ssh-user '$SSH_USER'")

TUNNEL_PORT=$(printf '%s' "$REG_JSON" | sed -n 's/.*"tunnel_port":[[:space:]]*\([0-9]*\).*/\1/p')
if [ -z "$TUNNEL_PORT" ]; then
    echo "Failed to parse tunnel_port from controller response: $REG_JSON" >&2
    exit 1
fi

cat > "$ROAM_DIR/worker.env" <<EOF
CONTROLLER=$CONTROLLER
CTRL_PORT=$CTRL_PORT
TUNNEL_PORT=$TUNNEL_PORT
LOCAL_SSH_PORT=$LOCAL_SSH_PORT
WORKER_ID=$WORKER_ID
EOF

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "$SCRIPT_DIR/roamgpu-worker.sh" ]; then
    cp "$SCRIPT_DIR/roamgpu-worker.sh" "$ROAM_DIR/roamgpu-worker.sh"
    chmod +x "$ROAM_DIR/roamgpu-worker.sh"
fi

echo "[roamgpu] Starting reverse SSH tunnel ($TUNNEL_PORT -> 127.0.0.1:$LOCAL_SSH_PORT)..."
setsid bash "$ROAM_DIR/roamgpu-worker.sh" > "$ROAM_DIR/worker.log" 2>&1 < /dev/null &
echo $! > "$ROAM_DIR/worker.pid"
echo "[roamgpu] Worker started (pid=$(cat "$ROAM_DIR/worker.pid"), tunnel_port=$TUNNEL_PORT)"
