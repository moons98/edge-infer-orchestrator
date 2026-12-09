#!/bin/bash
# DMS demo (step by step: DEMO_GUIDE.md). Run on the Rubik Pi 3, in the repository root, with an
# HDMI monitor and a USB webcam.
#   scripts/demo.sh                 live webcam, then the video file (q / Esc ends each part)
#   scripts/demo.sh live            live webcam only
#   scripts/demo.sh video [FILE]    video file only (default media/demo.mp4)
# Environment:
#   CAM=/dev/videoN   webcam device (default: the first USB camera found)
#   SIZE=WxH          webcam size (default 1280x720; e.g. 640x480 for a webcam without MJPEG)
#   HTTP=PORT         also serve the overlay to a browser at http://<board-ip>:PORT/
#   HEADLESS=1        no monitor: browser only (HTTP defaults to 8080)
#   SAVE_ONLY=1       no monitor, no browser: only save the results (for the video part)
# Keys in the window (or the buttons on the web page): d debug overlay, p performance panel,
# c recalibrate the road direction, q / Esc quit.
# Results: the video part saves the overlay video, the per-frame CSV, the latency table and the log
# to output/video_<time>/; the live part saves the same without the video to output/live_<time>/.
set -eo pipefail
cd "$(dirname "$0")/.."

MODE=${1:-all}
VIDEO=${2:-media/demo.mp4}
STAMP=$(date +%m%d_%H%M%S)

die() { echo "demo: $*" >&2; exit 1; }

# --- checks -----------------------------------------------------------------------------------
check_models() {
  local missing=0 dir f
  dir=$(awk '/^ *dir:/ {gsub(/"/, "", $2); print $2; exit}' config/models.yaml)
  for f in $(awk '/^ *path:/ {gsub(/"/, "", $2); print $2}' config/models.yaml); do
    [ -f "$dir/$f" ] || { echo "missing model: $dir/$f"; missing=1; }
  done
  [ $missing = 0 ] || die "model files are missing (they ship in models/; see README)"
}

find_camera() {
  [ -n "${CAM:-}" ] && { echo "$CAM"; return; }
  local v
  for v in /sys/class/video4linux/video*; do
    # USB camera, first node of the device (the second one is metadata)
    if readlink -f "$v/device" | grep -q /usb && [ "$(cat "$v/index" 2>/dev/null)" = 0 ]; then
      echo "/dev/$(basename "$v")"; return
    fi
  done
}

setup_display() {  # sets DARGS (runs in this shell so that die stops the script)
  local port=${HTTP:-}
  DARGS=()
  if [ "${SAVE_ONLY:-0}" = 1 ]; then
    echo "SAVE_ONLY: no window, no browser; results are saved only"
    return
  fi
  if [ "${HEADLESS:-0}" = 1 ]; then
    port=${port:-8080}
  else
    export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)} WAYLAND_DISPLAY=${WAYLAND_DISPLAY:-wayland-0}
    export QT_QPA_PLATFORM=wayland
    # the socket can outlive weston, so check the process too
    [ -S "$XDG_RUNTIME_DIR/$WAYLAND_DISPLAY" ] && pgrep -x weston > /dev/null ||
      die "no Wayland display. Connect the HDMI monitor and run
      sudo systemctl restart weston-autostart.service
or run without a monitor: HEADLESS=1 scripts/demo.sh (browser)
                       or SAVE_ONLY=1 scripts/demo.sh video (save the results only)"
    DARGS+=(--display)
  fi
  if [ -n "$port" ]; then
    DARGS+=(--http "$port")
    echo "overlay in a browser: http://$(hostname -I | awk '{print $1}'):$port/"
  fi
}

check_camera_mode() {  # warn when the webcam has no MJPEG 1280x720 at 30 fps (dms still runs)
  command -v v4l2-ctl > /dev/null || return 0
  if ! v4l2-ctl -d "$1" --list-formats-ext 2>/dev/null | awk '
      /\[[0-9]+\]:/ { mjpg = /MJPG/ }
      /Size:/ { size = /1280x720/ }
      /Interval:/ && mjpg && size && /\(30\.000 fps\)/ { ok = 1 }
      END { exit !ok }'; then
    echo "warning: $1 does not offer MJPEG 1280x720 at 30 fps; dms uses the nearest mode (if it is slow, try SIZE=640x480)"
  fi
}

# --- parts ------------------------------------------------------------------------------------
live() {
  local cam
  cam=$(find_camera)
  [ -n "$cam" ] || die "no USB webcam found (set CAM=/dev/videoN)"
  check_camera_mode "$cam"
  echo "== live: $cam   (look straight ahead for 3 s to set the road direction; q / Esc to end)"
  local size=() out=output/live_$STAMP
  [ -n "${SIZE:-}" ] && size=(--size "$SIZE")
  mkdir -p "$out"
  # no overlay video here: encoding it live costs CPU time and can make dms skip frames
  ./build/dms --source "usb:$cam" "${size[@]}" "${DARGS[@]}" \
    --csv "$out/frames.csv" --stats "$out/stats.csv" 2>&1 | tee "$out/dms.log"
  report "$out" "frames.csv, stats.csv, dms.log"
}

report() {  # alerts from the log, then where the results are
  echo
  echo "== alerts (seconds since the start)"
  grep '^EVENT' "$1/dms.log" | sed 's/^EVENT /  /' || echo "  none"
  echo "== results in $1/: $2"
}

video() {
  [ -f "$VIDEO" ] || die "no video $VIDEO (give one: scripts/demo.sh video FILE; see README)"
  local out=output/video_$STAMP
  mkdir -p "$out"
  echo "== video: $VIDEO -> $out/   (q / Esc to end early)"
  # --realtime: frames arrive at the file's own rate, as from the camera
  ./build/dms --source "$VIDEO" --realtime "${DARGS[@]}" \
    --out "$out/overlay.avi" --csv "$out/frames.csv" --stats "$out/stats.csv" 2>&1 | tee "$out/dms.log"
  report "$out" "overlay.avi, frames.csv, stats.csv, dms.log"
}

check_models
setup_display
scripts/build.sh > /dev/null || die "build failed (scripts/build.sh shows why)"
echo "(the first run compiles the NPU / GPU graphs into cache/, about 2.4 s; later runs about 0.5 s)"

case $MODE in
  all) live; video ;;
  live) live ;;
  video) video ;;
  *) die "unknown part '$MODE' (live | video)" ;;
esac
