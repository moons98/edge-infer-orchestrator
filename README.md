# Driver Monitoring System on Rubik Pi 3

A driver monitoring system (DMS) that runs on the Rubik Pi 3 (Qualcomm QCS6490). Five face
models run on the CPU, GPU and NPU (Hexagon HTP) together. Their results are combined on the CPU
to judge the driver's state from a USB webcam at 30 fps:

- **Drowsiness:** eyes closed for 3 s.
- **Distraction:** looking away from the road for about 3 s.
- **Face covered:** glasses, sunglasses or a mask.
- **Driver absent.**

The judgement and the alerts are drawn on the camera image.

| Model | Device | Rate | Used for |
|---|---|---|---|
| BlazeFace short-range (int8) | NPU | 5 Hz, or right away when the face is lost | finding the face |
| Face landmarks, 478 points (float) | GPU | every frame | eye opening (EAR), head pose, next frame's crop |
| Face blendshapes (int8) | NPU | 30 Hz | eye direction (eyeLook) |
| gaze-estimation-adas-0002 (float) | GPU | 30 Hz | gaze from the eye images, fused with the blendshape gaze |
| face_attrib_net w8a8 | NPU | 2 Hz | glasses / sunglasses / mask |

Source of each model:
- BlazeFace, face landmarks and face blendshapes come from MediaPipe Face Landmarker v2. The team
  quantized BlazeFace and the blendshapes to int8 (the blendshape input points are normalized on
  the CPU first).
- gaze-estimation-adas-0002 comes from the OpenVINO Open Model Zoo.
- face_attrib_net w8a8 comes from Qualcomm AI Hub Models.

All the models ship in `models/`, so nothing needs to be downloaded.

## 1. Requirements

| | Tested with |
|---|---|
| Board | Rubik Pi 3 (QCS6490), Ubuntu 24.04 (kernel 6.8.0-qcom) |
| Packages | `libtensorflow-lite-qcom-dev` 2.16.1, `libqnn-dev` 2.46 (QAIRT), `libopencv-dev` 4.6, `cmake` ≥ 3.16, `weston` |
| Camera | Logitech C920 (USB, 1280x720 MJPEG at 30 fps); any UVC webcam with MJPEG works |
| Monitor | HDMI. Optional: a browser can show the overlay instead (§4) |

The packages are in the Qualcomm Ubuntu image for the Rubik Pi. If one is missing:

```bash
sudo apt install cmake libopencv-dev libtensorflow-lite-qcom-dev libqnn-dev
```

## 2. Build (on the board)

```bash
cd edge-infer-orchestrator          # the unpacked submission, on the board
scripts/build.sh test               # build into build/ and run the unit tests
```

- `build.sh` also gives `build/dms` the `CAP_SYS_NICE` capability (`sudo setcap`, which asks for
  the password once). With it, the capture and worker threads run with real-time priority.
- Without the capability, dms still runs, on the normal scheduler.
- Building takes about a minute.
- The first run compiles the NPU / GPU graphs into `cache/`, which takes about 2 s. Later runs
  start in 0.3 s.

## 3. Demo

Connect the webcam and the HDMI monitor, then run:

```bash
scripts/demo.sh                     # live webcam, then the video file (q / Esc ends each part)
scripts/demo.sh live                # live webcam only
scripts/demo.sh video [FILE]        # video file only (default media/demo.mp4)
```

What `demo.sh` does:

- **Before starting:** checks the model files and the display, builds if needed, and finds the
  first USB camera.
- **Live part:** runs on the webcam.
  - Look straight ahead for about 3 s at the start: this sets the road direction (the panel says
    so while it waits).
  - Then try closing your eyes for 3 s, or looking away (left, right, down at the lap, up) for 3 s.
- **Video part:** runs the file at its own frame rate, as if it came from the camera.
  - It prints the alert times at the end.
  - It saves the run to `output/demo_<time>/`: the overlay video `overlay.avi`, the per-frame log
    `frames.csv`, the latency table `stats.csv` and `dms.log`.

The default video is `media/demo.mp4`: 54 s, 1280x720 at 30 fps, one driver with glasses.
Its expected alerts:

| Time (s) | Alert | What happens |
|---|---|---|
| 17.4 – 21.4 | DROWSY | eyes closed |
| 32.8 – 38.0 | DISTRACTED | looking away from the road |
| 45.2 – 46.2, 49.8 – 52.7 | DROWSY | eyes closed again, twice |

To use your own phone recording, convert it to the camera's size and rate first. This runs on a
PC with OpenCV:

```bash
python tools/prep_video.py clip.mp4 --fps 30 -o media/my_clip.avi
scripts/demo.sh video media/my_clip.avi
```

Keys in the window (the browser page has buttons for the same keys):

| Key | |
|---|---|
| `d` | debug overlay: face mesh, crop, head axes and the 3D fit, raw numbers |
| `p` | performance panel: per-model latency and rate, end-to-end latency |
| `c` | set the road direction again |
| `q` / `Esc` | quit |

Settings for `demo.sh` (environment variables):

| Variable | |
|---|---|
| `CAM=/dev/videoN` | which webcam (default: the first USB camera) |
| `HTTP=8080` | also show the overlay in a browser at `http://<board-ip>:8080/` |
| `HEADLESS=1` | no monitor, browser only (port 8080 unless `HTTP` is set) |

If the monitor stays black or `demo.sh` reports "no Wayland display", restart the desktop:

```bash
sudo systemctl restart weston-autostart.service
```

The display is mirrored, so the driver sees themselves as in a mirror. LEFT / RIGHT on the panel
are the driver's left and right. Set `display/mirror: 0` in [config/camera.yaml](config/camera.yaml)
to show the camera image as it is.

## 4. Running dms directly

`demo.sh` is a wrapper around `build/dms`. `./build/dms --help` lists every option.

```bash
./build/dms --source usb:/dev/video0 --display               # webcam on the monitor
./build/dms --source usb:/dev/video0 --http 8080             # webcam, overlay in a browser
./build/dms --source media/demo.mp4 --realtime --display     # video file at its own frame rate
./build/dms --source media/demo.mp4 --out o.avi --csv o.csv  # video file, every frame, to files
```

How a video file runs:

- Without `--realtime`, every frame is processed to completion, so each run gives the same CSV.
- With `--realtime`, frames arrive at the file's own rate and are dropped when the pipeline is
  busy, as with a camera.

Output options:

| Option | Writes |
|---|---|
| `--out F.avi` | the overlay video |
| `--csv F.csv` | per frame: EAR, eye state, head pose, gaze, accessories, judgement |
| `--timing F.csv` | per-frame stage times, from decode to display |
| `--stats F.csv` | the latency table printed at exit (p50 / p95 / p99 per model and stage) |
| `--trace F.json` | per-worker timeline, opens in https://ui.perfetto.dev |
| `--record F.mjpeg` | the webcam stream exactly as received, with each frame's timestamp in `F.mjpeg.ts.csv` |

A recording made with `--record F.mjpeg` replays with `--source F.mjpeg` on the same clock, so the
judgement matches the live run.

### Settings

Settings are read at start from four files in `config/`:

| File | What | Changed when |
|---|---|---|
| [camera.yaml](config/camera.yaml) | webcam exposure, gain, white balance, focus; display mirror | at the demo site (lighting) |
| [models.yaml](config/models.yaml) | model files, devices, rates, landmark thresholds | the model set changes |
| [runtime.yaml](config/runtime.yaml) | thread placement, delegate cache, result ages, filters | rarely |
| [dms.yaml](config/dms.yaml) | judgement: eyes, road direction, distraction, accessories, alerts | tuning the logic |

Rules for the settings:

- Each key belongs to one file. A key in the wrong file stops the program with a message.
- Flags and `--set path=value` override the files.
- `--print-config` shows the settings in effect.
- A run with `--csv` or `--stats` saves its settings next to the output (`run.config.yaml`).

```bash
./build/dms --set camera/gain=96 --set eyes/alarm_s=2.5 --source usb:/dev/video0 --display
./build/dms --models config/experiments/all_cpu.yaml --source media/demo.mp4 --realtime
```

[config/experiments/all_cpu.yaml](config/experiments/all_cpu.yaml) runs every model on the CPU.
It is the baseline the report compares the final placement against.

## 5. How it works

### Threads

Five kinds of threads, each waiting on a different thing:

| Thread | Waits on | Does |
|---|---|---|
| capture | the camera | grabs and decodes each frame, keeps only the newest |
| GPU worker | its job queue | landmarks, adas gaze; face tracking (next frame's crop, re-check against BlazeFace) |
| NPU worker | its job queue | BlazeFace, blendshapes, face_attrib |
| CPU worker | its job queue | head pose (PnP), both gazes, rejecting jumps, One Euro filters; hands the blendshapes and adas to their workers |
| main | results | EAR, judgement, drawing, display (JPEG / video encoding for `--http` / `--out` runs on its own thread) |

How they cooperate:

- Results go into mailboxes that keep only the latest value.
- A slow model never holds back a frame: frames that cannot be processed in time are dropped
  instead of queued.
- face_attrib runs on the NPU at the same time as the landmarks on the GPU.

### Per frame

1. The landmarks (GPU) run on the face crop from the previous frame. BlazeFace (NPU) re-checks
   the face at 5 Hz, or right away when tracking is lost.
2. The blendshapes (NPU) and the adas gaze (GPU) run in parallel on the new landmarks.
3. Head pose comes from fitting MediaPipe's canonical 3D face to the landmarks (`cv::solvePnP`).
4. Gaze is the head pose plus the eye-in-head direction:
   - It comes from the adas model while it agrees with the blendshape estimate, and from the
     blendshapes otherwise.
   - A value that jumps away from the track is left out.
5. The judgement filters each signal, decides per frame, debounces (0.2 s) and then times the
   debounced state:
   - **Eyes:** EAR, median of 3 frames, hysteresis 0.15 / 0.24. DROWSY after 2.8 s closed past
     the debounce, about 3 s after the eyes close.
   - **Gaze:** One Euro filter, road zone ±20° yaw / ±15° pitch (with hysteresis). DISTRACTED
     after 3 s off the road past the debounce.
   - **Alerts:** stay on at least 1 s.

Every threshold is in [config/dms.yaml](config/dms.yaml).

### Code

```
src/
  main.cpp          CLI, main loop: judgement, overlay, display, logs
  app/              config: the YAML files + command-line overrides
  infer/            tflite_model: one TFLite interpreter + delegate (XNNPACK CPU, GPU, QNN HTP)
  models/           face_models: pre/post-processing per model
                    head_pose: PnP head pose, gaze fusion; geometry: rotated crops
  orch/             worker: one thread per device; pipeline: per-frame flow, rates, mailboxes
                    affinity: core pinning and priority; trace / model_stat: timing
  dms/              judgement: eye_state, gaze_zone, alerts, presence, accessories, filters
  io/               frame_source (webcam, MIPI camera, file), capture thread, recorder,
                    mjpeg_server (overlay over HTTP)
  ui/               overlay drawing
tests/              unit tests: eye state machine, DMS judgement, workers / mailbox
config/             settings (§4); experiments/all_cpu.yaml
models/             model files; quantized/ holds the int8 models
scripts/            build.sh, demo.sh; board.sh (developing from a PC); fetch_models.sh
tools/              measurement and evaluation (§6)
```

The judgement and the workers do not depend on OpenCV or TFLite. Their unit tests also build on
a PC:

```bash
cmake -S . -B build-logic -DDMS_LOGIC_ONLY=ON && cmake --build build-logic && build-logic/test_dms
```

## 6. Reproducing the measurements

All of these run on the board in the repository root.

The report fed the same video as a C920-like MJPEG stream; `media/demo.mp4` is H.264. Decoding it
takes about 2.8 ms instead of about 7 ms, so the end-to-end latency comes out lower. The model
latencies and the alerts are the same.

| Measurement | Command |
|---|---|
| Latency of one run | `./build/dms --source media/demo.mp4 --realtime --stats s.csv --timing t.csv` (the table is also printed at exit) |
| 30-minute stability: temperatures, clocks, memory, latency per minute | `tools/long_run.sh 30 --source media/demo.mp4 --realtime --loop`, then `python3 tools/long_run_report.py output/long_<time>` |
| All on the CPU vs the final placement | the latency run, once more with `--models config/experiments/all_cpu.yaml` |
| Per-model latency on CPU / GPU / NPU | `tools/bench_devices.sh models/*.tflite models/quantized/*.tflite` |
| Alert timing against hand labels | `python3 tools/eval_alerts.py labels.csv frames.csv` (label format in the script) |

## 7. Developing from a PC

`scripts/board.sh` copies the repository to `~/dms-orchestrator` on the board with rsync and runs
commands there over ssh. The board address is `BOARD=ubuntu@<board-ip>`.

```bash
scripts/board.sh test               # sync, build, unit tests
scripts/board.sh demo live          # sync, then scripts/demo.sh on the board
scripts/board.sh run --source usb:/dev/video0 --http 8080
```

Notes:

- The sync deletes files that exist only on the board, except `output/`. Keep recordings under
  `output/`.
- [scripts/fetch_models.sh](scripts/fetch_models.sh) shows where each upstream model comes from
  and downloads them again (except the team's int8 BlazeFace and blendshapes).
