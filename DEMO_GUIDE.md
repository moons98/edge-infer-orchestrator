# Demo guide

Run everything on the Rubik Pi 3, in the repository root.

## 1. Requirements

- Rubik Pi 3 with Qualcomm's Ubuntu 24.04 image. Its packages are `libtensorflow-lite-qcom-dev`
  2.16, `libqnn-dev` 2.46, `libopencv-dev` 4.6, `cmake` and `weston`. If one is missing, install
  them:

  ```bash
  sudo apt install cmake libopencv-dev libtensorflow-lite-qcom-dev libqnn-dev
  ```

- USB webcam with MJPEG 1280x720 at 30 fps (tested: Logitech C920).
- HDMI monitor and a keyboard on the board.

## 2. Get the code and build

```bash
git clone https://github.com/moons98/edge-infer-orchestrator.git
cd edge-infer-orchestrator
scripts/build.sh test
```

It ends with `built build/dms`. sudo may ask for the password once: it lets `dms` use real-time
thread priority. The model files, including the quantized ones, are already in `models/`.

## 3. Demo

```bash
scripts/demo.sh video     # example video (media/demo.mp4)
scripts/demo.sh live      # USB webcam
HEADLESS=1 scripts/demo.sh live       # no monitor: open http://<board-ip>:8080/ in a browser
CAM=/dev/video0 scripts/demo.sh live  # pick the webcam yourself
```

**Calibration (both modes):** for the first 3 s the face must stay in view, then "LOOK STRAIGHT
AHEAD" asks you to look ahead and hold still for 3 s. It then shows "CALIBRATED", and alerts can
fire after that.

**Video:** plays the 52 s example clip with the overlay on the monitor, prints the alerts at the
end, and saves `overlay.avi`, `frames.csv`, `stats.csv` and `dms.log` to `output/demo_<time>/`.

**Live:** place the camera in front of you, slightly below eye level, 50–80 cm away. Then:

1. Sit still and look straight ahead until "CALIBRATED" appears (about 6 s).
2. Close your eyes for 3 s: DROWSY.
3. Look left, right, up or down for about 3 s: DISTRACTED.

**Keys:**
- `d`: debug view
- `p`: performance panel
- `c`: set straight ahead again
- `q`: quit
