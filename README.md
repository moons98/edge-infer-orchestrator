# edge-infer-orchestrator

Driver Monitoring System (DMS) demo on a Rubik Pi 3 (Qualcomm QCS6490). Several face models run on
the CPU, GPU and NPU (Hexagon HTP) at their own rates; their results are fused on the CPU into
eye state, head pose and gaze, and drawn on the camera image with alerts.

| Model | Source | Device | Rate | Used for |
|---|---|---|---|---|
| BlazeFace short-range (int8) | MediaPipe Face Landmarker v2, quantized by the team | HTP | 5 Hz, or right away when tracking is lost | finding the face |
| Face landmarks (478 points) | MediaPipe Face Landmarker v2 | GPU | every frame while tracking | EAR (eye closure), head pose, next frame's crop |
| Face blendshapes (52, int8) | MediaPipe Face Landmarker v2, quantized by the team | HTP | 30 Hz | eyeLook → gaze |
| face_attrib_net w8a8 | Qualcomm AI Hub Models | HTP | 2 Hz | glasses / sunglasses / mask |
| gaze-estimation-adas-0002 | OpenVINO Open Model Zoo (PINTO's ONNX → TFLite) | GPU | 30 Hz | second gaze estimate from the eye images, fused with the blendshape one |

Head pose comes from fitting MediaPipe's canonical 3D face to the landmarks (`cv::solvePnP`);
gaze is head pose plus the eye-in-head direction from the blendshape eyeLook coefficients. The adas
model gives a second gaze from both eye crops and the head pose. `models/gaze_source` picks the one
the judgement uses: `fused` (default) judges on adas while the two agree, each against its own road
baseline, and on blendshape while they do not (adas yaw goes wrong looking up or down); `blendshape`
or `adas` use one. Both are in the CSV (`bs_gaze_*`, `adas_*`, `gaze_src`) and drawn with the debug
overlay (purple, blue). Each frame's face position, head pose and gazes are also checked against the
track (a value that jumps is left out of the judgement; `gating/*` in runtime.yaml).

## Layout

```
src/
  infer/   tflite_model     one TFLite interpreter + delegate (XNNPACK CPU, TFLite GPU, QNN HTP / QNN GPU)
  models/  face_models      pre/post-processing per model; head_pose: PnP head pose, gaze fusion
           geometry         rotated ROI crops
  dms/     eye_state        eye open/closed state machine (debounce, hysteresis, PERCLOS)
  orch/    worker           one thread per device (CPU / GPU / NPU); models live on their device's worker
           pipeline         per-frame flow between workers, rate gating, result mailboxes
           trace            per-job timeline (Chrome trace JSON)
  io/      frame_source     MIPI camera, USB webcam, video file, image
           capture          capture thread, keeps the newest frame
           recorder         overlay video encoding on its own thread
           mjpeg_server     overlay as MJPEG over HTTP (no-monitor output) + key buttons
  ui/      overlay          drawing
  app/     config           settings: YAML file + command-line overrides
  main.cpp                  CLI, eye state machine, overlay / display / logs
tests/     unit tests: eye state machine, DMS judgement logic, workers / mailbox
scripts/   board.sh         sync / build / run on the board; fetch_models.sh
tools/     bench_devices.sh per-device latency (on the board), prep_video.py, ear_separation.py
           long_run.sh + long_run_report.py   stability run: temperatures, clocks, memory, latency per minute
           eval_alerts.py   score a run's CSV against hand labels (alert timing, missed / false alerts)
config/    camera.yaml, models.yaml, runtime.yaml, dms.yaml; experiments/ (other model placements)
models/    downloaded models (git-ignored)
```

## Setup

The code is edited on a workstation and built on the board. `scripts/board.sh` copies the
repository to `~/dms-orchestrator` on the board with rsync and runs commands there over ssh.

```bash
# 1. Models -> models/ (workstation; face_attrib_net needs `pip install qai-hub-models`)
scripts/fetch_models.sh

# 2. Board address (default ubuntu@192.168.50.140)
export BOARD=ubuntu@<board-ip>

# 3. Build on the board and run the unit tests
scripts/board.sh test
```

The judgement logic and its unit tests also build on a workstation without OpenCV or TFLite:
`cmake -S . -B build-logic -DDMS_LOGIC_ONLY=ON && cmake --build build-logic && build-logic/test_dms`.

Board packages: `libtensorflow-lite-qcom-dev`, `libqnn-dev`, OpenCV with GStreamer
(`qtiqmmfsrc` for the MIPI camera). The board image used here ships TFLite 2.16 and QAIRT 2.46.

## Run

```bash
scripts/board.sh run --source usb --display                 # USB webcam (1280x720 MJPEG, 30 fps) on the board's monitor
scripts/board.sh run --source usb --http 8080               # no monitor: open http://<board-ip>:8080/ in a browser
scripts/board.sh run --source cam --display                 # MIPI camera (IMX708, 14 fps)
scripts/board.sh run --source media/clip.avi --out out.avi --csv out.csv   # video file -> overlay video + per-frame log
```

Video files run in lockstep (every frame to completion, same CSV on every run); add `--realtime`
to feed a file like a 30 fps camera instead (frames are skipped when a worker is busy).
`--trace out.json` writes a per-worker timeline that opens in https://ui.perfetto.dev.
Every second the log shows end-to-end latency (frame ready -> landmarks / judgement / display),
result ages and per-model rate and latency; at exit a whole-run table gives queue / pre / infer /
post / total p50/p95/p99 per model. `--stats out.csv` saves that table, `--timing out.csv` the
per-frame stage times (any frame can be followed from decode to display; the decode and BGR->RGB
conversion on the capture thread and the judgement time are columns of their own).
All threads are pinned to the big cores (4-7) by default (`--layout none` turns that off), and the
capture thread and workers run SCHED_FIFO when the binary has CAP_SYS_NICE (`scripts/board.sh build`
sets it with `sudo setcap`; `--no-rt` turns it off).

`--http PORT` serves the same overlay as an MJPEG stream (JPEG encoding on its own thread, only
while a browser is connected; through ssh: `ssh -L 8080:localhost:8080 $BOARD`). The page has
buttons for the keys below and also takes them from the keyboard.

At start (and after `c`) the driver is asked to look straight ahead: the road direction is
taken from the last 3 s in which the head held still, and judging distraction starts once it is
set. Moving the head or losing the face starts it over, with the reason shown.

With `--display`: `d` toggles the debug overlay (mesh, ROI, head axes, raw numbers), `p` the
performance panel, `c` recalibrates the road baseline, `q` / Esc quits. `--out` records the same
overlay on its own thread.

Settings are read at start from four files in `config/`, split by who changes them:

| File | What | Changed when |
|---|---|---|
| [camera.yaml](config/camera.yaml) | webcam exposure, gain, white balance, focus | at the demo site |
| [models.yaml](config/models.yaml) | model files, devices, rates, thresholds tied to the landmark model (EAR, presence) | the model set changes |
| [runtime.yaml](config/runtime.yaml) | thread placement, delegate cache, result ages, filters | rarely |
| [dms.yaml](config/dms.yaml) | judgement: presence, eyes, baseline, distraction, accessories, alerts | tuning the logic |

Each key belongs to one file (a key in the wrong file stops the program with a message).
Experiments swap the models file for one under [config/experiments/](config/experiments/)
(all float as before the NPU models, all on the CPU, all int8 on the NPU, mixed = the default
without the adas gaze). Flags override the files, `--set path=value`
overrides any single key, and `--print-config` shows what is in effect. With `--csv` or
`--stats`, the settings a run used are saved next to it (`run.csv` -> `run.config.yaml`).

```bash
./build/dms --models config/experiments/npu_int8.yaml --source media/clip.avi --realtime
./build/dms --set camera/exposure=400 --set eyes/alarm_s=2.5 --source usb --http 8080
```

`./build/dms --help` lists every option: model paths and devices (`--det-dev gpu`, `--attr-dev htp`, ...),
per-model rates (`--det-hz`, `--bs-hz`, `--attr-hz`, `--adas-hz`), `--realtime` to play files at their own frame rate,
`--alarm-s` for the eyes-closed alarm.

Test videos from the demo webcam: `--record F.mjpeg` saves the stream exactly as the webcam sent
it (no overlay, no re-encoding; ~11 MB/s at 720p) with each frame's timestamp in `F.mjpeg.ts.csv`.
`--source F.mjpeg` replays it on those timestamps, so the judgement matches the live run (put
recordings under `bringup/logs/` on the board: `board.sh` sync deletes other board-only files).

```bash
./build/dms --source usb --record bringup/logs/take1.mjpeg --csv bringup/logs/take1_live.csv
./build/dms --source bringup/logs/take1.mjpeg --csv bringup/logs/take1_replay.csv
```

Evaluation: label a recording's intervals (`start,end,label` with closed / away / glasses /
sunglasses / mask / absent; format in `tools/eval_alerts.py`), run it with `--csv`, then
`python3 tools/eval_alerts.py labels.csv run.csv` gives each alert's timing error against the
alarm time (Euro NCAP: +-0.2 s), missed and false alerts, eye-closure and icon timing.
Stability: `tools/long_run.sh 12 --source F --realtime --loop --http 8080` on the board, then
`python3 tools/long_run_report.py bringup/logs/long_<time>`.

Or record a clip on a phone and convert it to the camera's size and rate, so time-based
logic sees real durations:

```bash
python tools/prep_video.py media/clip.mp4 --fps 30   # -> media/clip_1280x720_30fps.avi
```

Face videos and model files are git-ignored. Do not commit them.
