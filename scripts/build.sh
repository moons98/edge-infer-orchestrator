#!/bin/bash
# Build on the board (run in the repository root on the Rubik Pi 3).
#   scripts/build.sh          configure + build (Release) into build/
#   scripts/build.sh test     build, then run the unit tests
# Gives build/dms CAP_SYS_NICE (sudo setcap) so the capture thread and workers can run SCHED_FIFO;
# without it dms still runs, on the normal scheduler.
set -eo pipefail
cd "$(dirname "$0")/.."

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release > /dev/null
cmake --build build -j"$(nproc)" 2>&1 | grep -E 'error|warning|Error' || true
test -x build/dms || { echo "build failed: run 'cmake --build build' to see the full output"; exit 1; }

if ! getcap build/dms 2>/dev/null | grep -q cap_sys_nice; then
  sudo -n setcap cap_sys_nice+ep build/dms 2>/dev/null ||
    sudo setcap cap_sys_nice+ep build/dms ||
    echo "setcap failed: dms runs without real-time priority"
fi

if [ "${1:-}" = test ]; then
  ./build/test_eye_state && ./build/test_dms && ./build/test_orch
fi
echo "built build/dms"
