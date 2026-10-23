#!/bin/bash
# Download the models into models/ (git-ignored) and check their hashes.
#   scripts/fetch_models.sh            run on the workstation; scripts/board.sh sync copies models/ over
#
# MediaPipe Face Landmarker v2 comes as a .task zip (face detector, landmarks, blendshapes).
# face_attrib_net w8a8 comes from Qualcomm AI Hub Models: needs `pip install qai-hub-models`
# (QAI_HUB_MODELS=/path/to/qai-hub-models to pick a specific install).
# gaze-estimation-adas-0002 comes as PINTO's ONNX of the OpenVINO model and is converted to TFLite
# with onnx2tf (ONNX2TF=/path/to/onnx2tf); without it that model is skipped (run with
# --set models/adas_gaze/hz=0). models/quantized/ holds every quantized model: face_attrib w8a8
# from this script, the int8 MediaPipe models from the team (see the README there).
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
  [quantized/face_attrib_net_w8a8.tflite]=40f95a832459150e0ab4a56074e4f5a734f66bcaf2e5f2707dfe939a2adc002e
  # onnx2tf 1.26.3 / TensorFlow 2.19.0; another version may convert to a different (equivalent) file
  [gaze_estimation_adas_0002_float32.tflite]=a2fea7e7941460ba53cbbea30476ca45627ae03fba8dfb843bf3088984ebbd3d
)
ADAS_URL=https://s3.ap-northeast-2.wasabisys.com/pinto-model-zoo/091_gaze-estimation-adas-0002/resources_new_onnx_only.tar.gz
ADAS_ONNX_SHA256=f8f13707401547c7c5e146ba22da1bd6ada00f47ebf347be6d97c5acfaf4c2bd  # as downloaded (onnx2tf rewrites it in place)
ONNX2TF=${ONNX2TF:-onnx2tf}

mkdir -p "$OUT/quantized"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

echo "== MediaPipe face_landmarker.task"
curl -fsSL -o "$TMP/face_landmarker.task" "$TASK_URL"
unzip -q -o "$TMP/face_landmarker.task" -d "$TMP/task"
cp "$TMP"/task/{face_detector,face_landmarks_detector,face_blendshapes}.tflite "$OUT/"

echo "== qai-hub face_attrib_net w8a8"
"$QAI_HUB_MODELS" fetch face_attrib_net -r tflite -p w8a8 -o "$TMP/attrib" > "$TMP/attrib.log" 2>&1 ||
  { cat "$TMP/attrib.log"; exit 1; }
cp "$(find "$TMP/attrib" -name face_attrib_net.tflite)" "$OUT/quantized/face_attrib_net_w8a8.tflite"

echo "== gaze-estimation-adas-0002 (PINTO ONNX -> TFLite float32)"
if command -v "$ONNX2TF" > /dev/null; then
  curl -fsSL -o "$TMP/adas.tgz" "$ADAS_URL"
  tar -xzf "$TMP/adas.tgz" -C "$TMP"
  echo "$ADAS_ONNX_SHA256  $TMP/gaze_estimation_adas_0002.onnx" | sha256sum -c --quiet
  (cd "$TMP" && "$ONNX2TF" -i gaze_estimation_adas_0002.onnx -o adas > adas.log 2>&1) || { tail -20 "$TMP/adas.log"; exit 1; }
  cp "$TMP/adas/gaze_estimation_adas_0002_float32.tflite" "$OUT/"
else
  echo "skipped: $ONNX2TF not found (pip install onnx2tf tensorflow tf_keras onnx onnxsim onnx_graphsurgeon sng4onnx psutil)"
fi

echo "== check"
for f in "${!SHA256[@]}"; do
  [ -f "$OUT/$f" ] || { echo "missing   $f"; continue; }
  got=$(sha256sum "$OUT/$f" | cut -d' ' -f1)
  if [ "$got" = "${SHA256[$f]}" ]; then echo "ok        $f"; else echo "MISMATCH  $f ($got)"; fi
done
