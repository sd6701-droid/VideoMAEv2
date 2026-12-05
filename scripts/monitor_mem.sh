#!/usr/bin/env bash
# Log memory of the current Slurm job every N seconds, to find leaks / OOM causes.
# Run it in the same srun session (or `srun --jobid=<id> --overlap --pty bash`):
#     bash scripts/monitor_mem.sh /path/to/mem.log 30
# Columns:
#   cgroup_gb : what Slurm's OOM killer actually counts (RSS + page cache + /dev/shm)
#   rss_gb    : summed RSS of all training processes (over-counts shared pages)
#   shm_gb    : /dev/shm in use (DataLoader batches travel through here)
#   nproc     : number of training processes (main + workers + pin thread host)
OUT=${1:-mem.log}
EVERY=${2:-30}

# find this job's memory cgroup (v1 or v2)
CG=$(grep -E '(^0::|memory)' /proc/self/cgroup | head -1 | cut -d: -f3)
if [ -f "/sys/fs/cgroup/memory${CG}/memory.usage_in_bytes" ]; then
    CGFILE="/sys/fs/cgroup/memory${CG}/memory.usage_in_bytes"
elif [ -f "/sys/fs/cgroup${CG}/memory.current" ]; then
    CGFILE="/sys/fs/cgroup${CG}/memory.current"
else
    CGFILE=""
fi
echo "cgroup file: ${CGFILE:-not found}" | tee -a "$OUT"
echo "time      cgroup_gb  rss_gb  shm_gb  nproc" | tee -a "$OUT"

while true; do
    PIDS=$(pgrep -d, -f run_mae_pretraining.py)
    if [ -n "$PIDS" ]; then
        RSS=$(ps -o rss= -p "$PIDS" | awk '{s+=$1} END {printf "%.1f", s/1048576}')
        NP=$(echo "$PIDS" | tr ',' '\n' | wc -l)
    else
        RSS=0; NP=0
    fi
    if [ -n "$CGFILE" ]; then
        CGM=$(awk '{printf "%.1f", $1/1073741824}' "$CGFILE")
    else
        CGM=NA
    fi
    SHM=$(df -k /dev/shm | awk 'NR==2 {printf "%.1f", $3/1048576}')
    printf "%s  %9s  %6s  %6s  %5s\n" "$(date +%H:%M:%S)" "$CGM" "$RSS" "$SHM" "$NP" | tee -a "$OUT"
    sleep "$EVERY"
done
