#!/bin/bash
# Workstation -> Rubik Pi helper. The board mirrors this repo at ~/dms-orchestrator.
#   scripts/board.sh sync            rsync sources, models, archive/media + archive/models
#   scripts/board.sh build           sync + cmake build on the board
#   scripts/board.sh test            build + run unit tests (eye state, DMS logic, workers/mailbox)
#   scripts/board.sh run [dms args]  build + run ./build/dms (Wayland env set for --display)
#   scripts/board.sh demo [part]     sync + scripts/demo.sh on the board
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
  ssh "$BOARD" "cd $REMOTE && scripts/build.sh"
}
remote() {
  # Wayland session of the logged-in desktop user, so --display works over ssh.
  ssh -t "$BOARD" "cd $REMOTE && export XDG_RUNTIME_DIR=/run/user/\$(id -u) WAYLAND_DISPLAY=wayland-0 QT_QPA_PLATFORM=wayland && $*"
}

cmd=${1:-build}; shift || true
case $cmd in
  sync) sync ;;
  build) build ;;
  test) sync && ssh "$BOARD" "cd $REMOTE && scripts/build.sh test" ;;
  demo) sync && remote scripts/demo.sh "$@" ;;
  run) build && remote ./build/dms "$@" ;;
  shell) remote "$@" ;;
  *) echo "unknown command $cmd"; exit 1 ;;
esac
