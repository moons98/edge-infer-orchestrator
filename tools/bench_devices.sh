#!/bin/bash
# Run on the board: benchmark each .tflite on CPU / GPU / HTP with TFLite benchmark_model.
# usage: tools/bench_devices.sh models/*.tflite      (RUNS=200 to change the run count)
RUNS=${RUNS:-100}
QNN="--external_delegate_path=libQnnTFLiteDelegate.so --external_delegate_options=backend_type:htp;htp_performance_mode:2"

avg() { grep -E "^Timings" | tail -1 | sed -E 's/.*avg=([0-9.]+).*/\1/' | awk '{printf "%8.2f ms", $1/1000}'; }

printf "%-48s %12s %12s %12s\n" model CPU4 GPU HTP
for m in "$@"; do
  B="benchmark_model --graph=$m --num_runs=$RUNS --warmup_runs=10"
  cpu=$($B --num_threads=4 --use_xnnpack=true 2>&1 | avg)
  gpu=$($B --use_gpu=true 2>&1 | avg)
  htp=$($B $QNN 2>&1 | avg)
  printf "%-48s %12s %12s %12s\n" "$(basename $(dirname $m))/$(basename $m)" "$cpu" "$gpu" "$htp"
done
