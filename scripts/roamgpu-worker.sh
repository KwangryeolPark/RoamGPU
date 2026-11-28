#!/usr/bin/env bash
# Maintain persistent outbound reverse SSH tunnel from worker to controller.
set -uo pipefail

ROAM_DIR="$HOME/.roamgpu"
ENV_FILE="$ROAM_DIR/worker.env"

if [ ! -f "$ENV_FILE" ]; then
    echo "Missing $ENV_FILE. Run roamgpu-bootstrap.sh first." >&2
    exit 1
fi

# shellcheck source=/dev/null
source "$ENV_FILE"

while true; do
    echo "[$(date -Is)] Connecting reverse tunnel ${TUNNEL_PORT}:127.0.0.1:${LOCAL_SSH_PORT} -> ${CONTROLLER}:${CTRL_PORT}"
    ssh -N \
        -p "${CTRL_PORT:-22}" \
        -o BatchMode=yes \
        -o ExitOnForwardFailure=yes \
        -o ServerAliveInterval=30 \
        -o ServerAliveCountMax=3 \
        -o StrictHostKeyChecking=accept-new \
        -R "127.0.0.1:${TUNNEL_PORT}:127.0.0.1:${LOCAL_SSH_PORT:-22}" \
        "${CONTROLLER}" || true
    echo "[$(date -Is)] Tunnel disconnected; reconnecting in 5s..."
    sleep 5
done
