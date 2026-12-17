#!/usr/bin/env bash
# Usage: roamgpu-run-job.sh <job_dir> <workdir> <cuda_visible_devices> <pre_cmd_b64> <cmd_b64>
set -euo pipefail

JOB_DIR="$1"
WORKDIR="$2"
CUDA_DEVS="$3"
PRE_CMD_B64="$4"
CMD_B64="$5"

# Expand leading ~/ if passed literally
eval JOB_DIR_EXP="$JOB_DIR"
eval WORKDIR_EXP="$WORKDIR"

mkdir -p "$JOB_DIR_EXP" "$WORKDIR_EXP"

decode_b64() {
    if [ -z "$1" ]; then
        return 0
    fi
    printf '%s' "$1" | base64 -d 2>/dev/null || printf '%s' "$1" | base64 -D 2>/dev/null
}

PRE_CMD=$(decode_b64 "$PRE_CMD_B64")
USER_CMD=$(decode_b64 "$CMD_B64")

RUNNER="$JOB_DIR_EXP/run.sh"
cat > "$RUNNER" <<EOF
#!/usr/bin/env bash
# Keep the recorder outside the shell running the worker setup and job.
(
set -o pipefail
cd $(printf '%q' "$WORKDIR_EXP") || exit
EOF

if [ -n "$CUDA_DEVS" ]; then
    printf 'export CUDA_VISIBLE_DEVICES=%q\n' "$CUDA_DEVS" >> "$RUNNER"
fi
if [ -n "$PRE_CMD" ]; then
    printf '%s\n' "$PRE_CMD" >> "$RUNNER"
fi

cat >> "$RUNNER" <<EOF
$USER_CMD
)
RC=\$?
printf '%s\\n' "\$RC" > $(printf '%q' "$JOB_DIR_EXP/exit_code.tmp") &&
mv $(printf '%q' "$JOB_DIR_EXP/exit_code.tmp") $(printf '%q' "$JOB_DIR_EXP/exit_code")
exit \$RC
EOF

chmod +x "$RUNNER"

setsid bash "$RUNNER" > "$JOB_DIR_EXP/stdout.log" 2> "$JOB_DIR_EXP/stderr.log" < /dev/null &
PID=$!
echo "$PID" > "$JOB_DIR_EXP/pid"
echo "$PID"
