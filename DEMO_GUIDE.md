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
- HDMI monitor and a keyboard on the board, or a browser on another PC on the same network.

## 2. Get the code and build

```bash
git clone https://github.com/moons98/edge-infer-orchestrator.git
cd edge-infer-orchestrator
scripts/build.sh test
```

It ends with `built build/dms`. sudo may ask for the password once: it lets `dms` use real-time
thread priority. The model files, including the quantized ones, are already in `models/`.

## 3. Demo

**With a monitor on the board** (HDMI), the overlay opens in a window:

```bash
scripts/demo.sh video     # example video (media/demo.mp4)
scripts/demo.sh live      # USB webcam
```

**Without a monitor, in a browser:** open `http://<board-ip>:8080/` on a PC on the same network:

```bash
HEADLESS=1 scripts/demo.sh video
HEADLESS=1 scripts/demo.sh live
```

**Without a monitor, results only:** no window and no browser; the video runs and its results
are saved:

```bash
SAVE_ONLY=1 scripts/demo.sh video
```

If the webcam is not found, name it: `CAM=/dev/video0 scripts/demo.sh live`.

**Calibration (video and live):** for the first 3 s the face must stay in view, then "LOOK STRAIGHT
AHEAD" asks you to look ahead and hold still for 3 s. It then shows "CALIBRATED", and alerts can
fire after that.

**Video:** feeds the 52 s example clip at its own frame rate, as if it came from the camera.

**Live:** place the camera in front of you, slightly below eye level, 50–80 cm away. Then:

1. Sit still and look straight ahead until "CALIBRATED" appears (about 6 s).
2. Close your eyes for 3 s: DROWSY.
3. Look left, right, up or down for about 3 s: DISTRACTED.

**Keys** (in the browser, the buttons on the page):
- `d`: debug view
- `p`: performance panel
- `c`: set straight ahead again
- `q`: quit

**Results:** each run, in all three ways, prints the alerts at the end and saves its results.
Quit with `q` (or the button in the browser): Ctrl-C leaves `stats.csv` out.

| Mode | Folder | Files |
|---|---|---|
| video | `output/video_<time>/` | `overlay.avi` (video with the overlay), `frames.csv` (per frame), `stats.csv` (latency), `dms.log` |
| live | `output/live_<time>/` | the same without `overlay.avi` |
