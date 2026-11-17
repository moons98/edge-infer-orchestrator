#!/bin/bash
# Workstation -> Rubik Pi helper. The board mirrors this repo at ~/dms-orchestrator.
#   scripts/board.sh sync            rsync sources, models, archive/media + archive/models
#   scripts/board.sh build           sync + cmake build on the board
#   scripts/board.sh test            build + run unit tests (eye state, DMS logic, workers/mailbox)
#   scripts/board.sh run [dms args]  build + run ./build/dms (Wayland env set for --display)
#   scripts/board.sh shell CMD...    run a command in ~/dms-orchestrator on the board
set -e
BOARD=${BOARD:-ubuntu@192.168.50.140}
REMOTE=dms-orchestrator
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

sync() {
  rsync -a --delete --exclude build --exclude cache --exclude .git --exclude output --exclude 'archive/logs' --exclude 'archive/scripts' "$ROOT/" "$BOARD:$REMOTE/"
}
build() {
  sync
  ssh "$BOARD" "cd $REMOTE && cmake -S . -B build -DCMAKE_BUILD_TYPE=Release > /dev/null && cmake --build build -j8 2>&1 | grep -E 'error|warning|Error' ; test -x build/dms"
  # SCHED_FIFO for the capture thread and workers (dms falls back to normal priority without it).
  ssh "$BOARD" "cd $REMOTE && (sudo -n setcap cap_sys_nice+ep build/dms 2>/dev/null || echo 'setcap failed: dms runs without real-time priority')"
}
remote() {
  # Wayland session of the logged-in desktop user, so --display works over ssh.
  ssh -t "$BOARD" "cd $REMOTE && export XDG_RUNTIME_DIR=/run/user/\$(id -u) WAYLAND_DISPLAY=wayland-0 QT_QPA_PLATFORM=wayland && $*"
}

cmd=${1:-build}; shift || true
case $cmd in
  sync) sync ;;
  build) build ;;
  test) build && remote "./build/test_eye_state && ./build/test_dms && ./build/test_orch" ;;
  run) build && remote ./build/dms "$@" ;;
  shell) remote "$@" ;;
  *) echo "unknown command $cmd"; exit 1 ;;
esac
