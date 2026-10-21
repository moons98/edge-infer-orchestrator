#!/bin/bash
# Long stability run on the board: dms for MINUTES while temperatures, clocks and memory are
# sampled every 5 s. Run in ~/dms-orchestrator on the board, then summarise with
# tools/long_run_report.py <out dir>.
#   tools/long_run.sh 12 --source bringup/media/my_video_1280x720_30fps.avi --realtime --loop
#   tools/long_run.sh 10 --source usb
# Output: bringup/logs/long_<time>/ dms.log, stats.csv, timing.csv, sys.csv
set -e
MINUTES=${1:?usage: long_run.sh MINUTES dms-args...}
shift
OUT=bringup/logs/long_$(date +%m%d_%H%M%S)
mkdir -p "$OUT"
FRAMES=$((MINUTES * 60 * 30))  # 30 fps sources; the run also ends when the source does

./build/dms "$@" --max-frames "$FRAMES" --stats "$OUT/stats.csv" --timing "$OUT/timing.csv" > "$OUT/dms.log" 2>&1 &
PID=$!

zone_max() {  # highest temperature (C) among thermal zones whose type matches $1
  local m=0
  for z in /sys/class/thermal/thermal_zone*; do
    if [[ $(cat "$z/type") =~ $1 ]]; then
      local v; v=$(cat "$z/temp" 2>/dev/null || echo 0)
      (( v > m )) && m=$v
    fi
  done
  awk -v m="$m" 'BEGIN { printf "%.1f", m / 1000 }'
}

echo "s,cpu_c,gpu_c,npu_c,skin_c,ddr_c,cpu4_mhz,cpu7_mhz,gpu_mhz,rss_mb,threads,mem_avail_mb" > "$OUT/sys.csv"
T0=$(date +%s)
while kill -0 $PID 2>/dev/null; do
  rss=$(awk '/VmRSS/ {print $2}' /proc/$PID/status 2>/dev/null || echo 0)
  thr=$(awk '/Threads/ {print $2}' /proc/$PID/status 2>/dev/null || echo 0)
  echo "$(( $(date +%s) - T0 )),$(zone_max '^cpu[0-9]+-thermal'),$(zone_max '^gpuss'),$(zone_max '^nspss'),$(zone_max 'skin'),$(zone_max '^ddr'),$(( $(cat /sys/devices/system/cpu/cpu4/cpufreq/scaling_cur_freq) / 1000 )),$(( $(cat /sys/devices/system/cpu/cpu7/cpufreq/scaling_cur_freq) / 1000 )),$(( $(cat /sys/class/kgsl/kgsl-3d0/gpuclk) / 1000000 )),$(( rss / 1024 )),$thr,$(( $(awk '/MemAvailable/ {print $2}' /proc/meminfo) / 1024 ))" >> "$OUT/sys.csv"
  sleep 5
done
wait $PID || true
echo "$OUT"
