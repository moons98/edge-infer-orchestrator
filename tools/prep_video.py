"""Convert a phone recording into a test input that matches the board camera.

Phone clips are usually 1080p/4K, 30/60 fps, HEVC, sometimes portrait with rotation
metadata. The MIPI camera gives 1280x720 @ 14 fps and the USB webcam 1280x720 @ 30 fps,
so we resample to that: frames are picked by timestamp (not every Nth frame), so the
output duration matches the original and time-based logic (alarm timers) stays valid.

usage (workstation, needs OpenCV built with ffmpeg):
  python tools/prep_video.py media/IMG_1234.MOV                 # -> IMG_1234_1280x720_14fps.avi
  python tools/prep_video.py media/IMG_1234.MOV --fps 30 --rotate 90 -o media/drive_30fps.avi
"""
import argparse
import os

import cv2

ROTATE = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def fit(frame, w, h):
    """Resize keeping aspect, then center-crop to exactly w x h (no letterbox bars)."""
    fh, fw = frame.shape[:2]
    s = max(w / fw, h / fh)
    frame = cv2.resize(frame, (round(fw * s), round(fh * s)), interpolation=cv2.INTER_AREA)
    y0 = (frame.shape[0] - h) // 2
    x0 = (frame.shape[1] - w) // 2
    return frame[y0:y0 + h, x0:x0 + w]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("-o", "--out")
    ap.add_argument("--fps", type=float, default=14)
    ap.add_argument("--size", default="1280x720")
    ap.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], default=0,
                    help="extra clockwise rotation if the clip still comes out sideways")
    a = ap.parse_args()
    w, h = map(int, a.size.split("x"))
    out = a.out or os.path.splitext(a.src)[0] + f"_{w}x{h}_{a.fps:g}fps.avi"

    cap = cv2.VideoCapture(a.src)  # OpenCV applies the clip's rotation metadata by default
    if not cap.isOpened():
        raise SystemExit(f"cannot open {a.src}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    wr = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"MJPG"), a.fps, (w, h))

    n_in = n_out = 0
    next_t = 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = n_in / src_fps
        n_in += 1
        if t + 1e-6 < next_t:
            continue
        next_t += 1.0 / a.fps
        if a.rotate:
            frame = cv2.rotate(frame, ROTATE[a.rotate])
        wr.write(fit(frame, w, h))
        n_out += 1
    wr.release()
    print(f"{a.src}: {n_in} frames @ {src_fps:.2f}fps ({n_in / src_fps:.1f}s) -> "
          f"{out}: {n_out} frames @ {a.fps:g}fps ({n_out / a.fps:.1f}s) {w}x{h}")


if __name__ == "__main__":
    main()
