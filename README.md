# Driver Monitoring System on Rubik Pi 3

A driver monitoring system (DMS) on the Rubik Pi 3 (Qualcomm QCS6490). Five face models run on the
GPU and NPU at the same time. The CPU combines their results to judge the driver from a 30 fps
USB webcam:

- **Drowsiness:** eyes closed for 3 s.
- **Distraction:** looking away from the road for about 3 s.
- **Accessories:** glasses, sunglasses or a mask.
- **Presence:** whether a driver is in front of the camera.

**To run the demo, follow [DEMO_GUIDE.md](DEMO_GUIDE.md).**

## Models

| Model | Device | Rate | Used for |
|---|---|---|---|
| BlazeFace (int8) | NPU | 5 Hz, or at once when the face is lost | finding the face |
| Face landmarks, 478 points (float) | GPU | every frame | eye opening (EAR), head pose, tracking |
| Face blendshapes (int8) | NPU | 30 Hz | eye direction → gaze |
| gaze-estimation-adas-0002 (float) | GPU | 30 Hz | gaze from the eye images |
| face_attrib_net (w8a8) | NPU | 2 Hz | glasses / sunglasses / mask |

Sources:
- BlazeFace, landmarks and blendshapes: MediaPipe Face Landmarker v2. BlazeFace and the
  blendshapes were quantized to int8 by the team.
- adas: OpenVINO Open Model Zoo.
- face_attrib_net: Qualcomm AI Hub.

All model files are in `models/`. [scripts/fetch_models.sh](scripts/fetch_models.sh) records where
each one comes from and can download them again (except the team's int8 files).

## How it works

The code is C++17 on the TFLite 2.16 C API. Each device is reached through its delegate:

| Device | Delegate |
|---|---|
| CPU | XNNPACK |
| GPU | GPU delegate (OpenCL) |
| NPU | QNN delegate (HTP) |

| Thread | Does |
|---|---|
| capture | reads and decodes the webcam frame (MJPEG), keeps only the newest |
| GPU worker | landmarks, adas gaze, face tracking |
| NPU worker | BlazeFace, blendshapes, face_attrib |
| CPU worker | head pose (solvePnP), gaze, rejecting jumps, One Euro filters |
| main | EAR, judgement, drawing, display |

Workers hand results over through mailboxes that keep only the latest value. A frame that cannot
be processed in time is dropped, never queued.

The judgement first decides per frame, then debounces the decision for 0.2 s, then times the
debounced state:
- DROWSY after 2.8 s of closed eyes past the debounce.
- DISTRACTED after 3 s off the road past the debounce.

Thresholds are in [config/dms.yaml](config/dms.yaml).

```
src/
  main.cpp   command line, main loop
  app/       settings (YAML files + command-line overrides)
  infer/     one TFLite interpreter + delegate per model
  models/    pre/post-processing per model, head pose, gaze
  orch/      device workers, per-frame flow, rates, mailboxes, timing
  dms/       judgement: eyes, road direction, gaze zone, accessories, alerts (no OpenCV / TFLite)
  io/        webcam / video input, recording, overlay over HTTP
  ui/        overlay drawing
tests/       unit tests (judgement, workers)
config/      camera.yaml, models.yaml, runtime.yaml, dms.yaml; experiments/all_cpu.yaml
models/      model files
media/       demo.mp4, the example video
scripts/     build.sh, demo.sh; board.sh (from a PC)
tools/       measurement scripts
```

## Running dms directly

`scripts/demo.sh` wraps `build/dms`. `./build/dms --help` lists every option.

```bash
./build/dms --source usb --display                              # webcam on the monitor
./build/dms --source media/demo.mp4 --realtime --display        # video at its own frame rate
./build/dms --source media/demo.mp4 --csv run.csv --stats s.csv # per-frame log, latency table
./build/dms --set eyes/alarm_s=2.5 --print-config               # override a setting, show all
```

## Reproducing the report's measurements

| Measurement | Command (on the board) |
|---|---|
| Latency | `./build/dms --source media/demo.mp4 --realtime --stats s.csv --timing t.csv` |
| All models on the CPU | the same, with `--models config/experiments/all_cpu.yaml` |
| 30-minute stability | `tools/long_run.sh 30 --source media/demo.mp4 --realtime --loop`, then `python3 tools/long_run_report.py output/long_<time>` |
| Per-model latency per device | `tools/bench_devices.sh models/*.tflite models/quantized/*.tflite` |

The report fed this video as a C920-like MJPEG stream. `demo.mp4` is H.264, which decodes about
4 ms faster, so its end-to-end latency comes out lower.

## From a PC

[scripts/board.sh](scripts/board.sh) copies the repository to the board over ssh and runs
commands there:

```bash
BOARD=ubuntu@<board-ip> scripts/board.sh test
BOARD=ubuntu@<board-ip> scripts/board.sh demo video
```
