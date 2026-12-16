#!/usr/bin/env bash
set -euo pipefail

HOSTNAME_VAL=$(hostname 2>/dev/null || uname -n)
OS_INFO=$(uname -sr 2>/dev/null || echo "Linux")
CPU_COUNT=$(nproc 2>/dev/null || grep -c '^processor' /proc/cpuinfo 2>/dev/null || echo 1)

RAM_TOTAL_MB=0
RAM_FREE_MB=0
if [ -r /proc/meminfo ]; then
    RAM_TOTAL_MB=$(awk '/^MemTotal:/ {printf "%d", $2/1024}' /proc/meminfo)
    RAM_FREE_MB=$(awk '/^MemAvailable:/ {printf "%d", $2/1024}' /proc/meminfo)
fi

GPU_JSON="[]"
if command -v nvidia-smi >/dev/null 2>&1; then
    RAW_GPUS=$(nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.free,memory.used,utilization.gpu --format=csv,noheader,nounits 2>/dev/null || true)
    if [ -n "$RAW_GPUS" ]; then
        GPU_JSON=$(printf '%s\n' "$RAW_GPUS" | awk -F', *' '
        BEGIN { printf "[" }
        function metric(value) { return value ~ /^[0-9]+$/ ? value + 0 : "null" }
        NF >= 5 {
            if (count > 0) printf ","
            gsub(/"/, "\\\"", $2)
            gsub(/"/, "\\\"", $3)
            printf "{\"index\":%d,\"uuid\":\"%s\",\"model\":\"%s\",\"vram_total_mb\":%d,\"vram_free_mb\":%d,\"vram_used_mb\":%s,\"utilization_percent\":%s}", $1, $2, $3, $4, $5, metric($6), metric($7)
            count++
        }
        END { printf "]" }')
    fi
fi

printf '{"hostname":"%s","os_info":"%s","cpu_count":%d,"ram_total_mb":%d,"ram_free_mb":%d,"gpus":%s}\n' \
    "$HOSTNAME_VAL" "$OS_INFO" "$CPU_COUNT" "$RAM_TOTAL_MB" "$RAM_FREE_MB" "$GPU_JSON"
