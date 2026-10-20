#!/bin/bash
# Download the four models into models/ (git-ignored) and check their hashes.
#   scripts/fetch_models.sh            run on the workstation; scripts/board.sh sync copies models/ over
#
# MediaPipe Face Landmarker v2 comes as a .task zip (face detector, landmarks, blendshapes).
# face_attrib_net w8a8 comes from Qualcomm AI Hub Models: needs `pip install qai-hub-models`
# (QAI_HUB_MODELS=/path/to/qai-hub-models to pick a specific install).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/models"
QAI_HUB_MODELS=${QAI_HUB_MODELS:-qai-hub-models}
TASK_URL=https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task

# Files the app was tested with. "latest" upstream may move; a mismatch is a warning, not an error.
declare -A SHA256=(
  [face_detector.tflite]=b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f
  [face_landmarks_detector.tflite]=c7d54204ce0448474c7f3fa9af494787c0965cbdd6f20fc72867e43046bd43d5
  [face_blendshapes.tflite]=4f36dded049db18d76048567439b2a7f58f1daabc00d78bfe8f3ad396a2d2082
  [face_attrib_net_w8a8.tflite]=40f95a832459150e0ab4a56074e4f5a734f66bcaf2e5f2707dfe939a2adc002e
)

mkdir -p "$OUT"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

echo "== MediaPipe face_landmarker.task"
curl -fsSL -o "$TMP/face_landmarker.task" "$TASK_URL"
unzip -q -o "$TMP/face_landmarker.task" -d "$TMP/task"
cp "$TMP"/task/{face_detector,face_landmarks_detector,face_blendshapes}.tflite "$OUT/"

echo "== qai-hub face_attrib_net w8a8"
"$QAI_HUB_MODELS" fetch face_attrib_net -r tflite -p w8a8 -o "$TMP/attrib" > "$TMP/attrib.log" 2>&1 ||
  { cat "$TMP/attrib.log"; exit 1; }
cp "$(find "$TMP/attrib" -name face_attrib_net.tflite)" "$OUT/face_attrib_net_w8a8.tflite"

echo "== check"
for f in "${!SHA256[@]}"; do
  got=$(sha256sum "$OUT/$f" | cut -d' ' -f1)
  if [ "$got" = "${SHA256[$f]}" ]; then echo "ok        $f"; else echo "MISMATCH  $f ($got)"; fi
done
