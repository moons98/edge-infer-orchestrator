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

## 2. Build

```bash
scripts/build.sh test
```

It ends with `built build/dms`. sudo may ask for the password once: it lets `dms` use real-time
thread priority.

## 3. Demo

```bash
scripts/demo.sh video     # example video (media/demo.mp4)
scripts/demo.sh live      # USB webcam
```

**Video:** plays the 54 s clip and prints the alerts at the end. Expected:

| Time (s) | Alert |
|---|---|
| 17.4 | DROWSY (eyes closed) |
| 32.8 | DISTRACTED (looking away) |
| 45.2, 49.8 | DROWSY |

**Live:** place the camera in front of you, slightly below eye level, 50–80 cm away. Then:

1. Sit still and look straight ahead for about 3 s, until "LOOK STRAIGHT AHEAD" goes away.
2. Close your eyes for 3 s: DROWSY.
3. Look left, right, up or down for about 3 s: DISTRACTED.

**Keys:**
- `d`: debug view
- `p`: performance panel
- `c`: set straight ahead again
- `q`: quit

## 4. If something goes wrong

| Problem | Fix |
|---|---|
| Monitor black, or `no Wayland display` | `sudo systemctl restart weston-autostart.service` |
| No monitor | `HEADLESS=1 scripts/demo.sh live`, then open `http://<board-ip>:8080/` |
| Wrong webcam, or `no USB webcam found` | `CAM=/dev/video0 scripts/demo.sh live` |
| `warning: webcam ...` (no MJPEG, or below 30 fps) | `SIZE=640x480 scripts/demo.sh live` |
| Image too dark or too bright | change `gain` / `exposure` in `config/camera.yaml` |
| Your own video | convert it on a PC: `python tools/prep_video.py clip.mp4 --fps 30 -o clip.avi`, then `scripts/demo.sh video clip.avi` |
