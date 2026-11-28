# MediaPipe v2 NPU 모델 (RUBIK Pi 3)

`mediapipe_v2_tflite/`의 float 모델 3개를 int8로 양자화한 최종 파일이다. QCS6490 NPU(Hexagon HTP)에서 그래프 전체가 한 번에 돈다(노드 100% 위임, 1 partition).

**입출력은 float32이고 텐서 이름, shape, 출력 순서가 원본과 같다.** 양자화와 역양자화는 모델 안에서 하므로 scale이나 zero_point를 따로 처리할 필요가 없다. 지금 쓰는 전처리·후처리 코드는 그대로 두고 모델 경로와 delegate만 바꾸면 된다. 단, blendshape는 입력을 정규화해서 넣어야 한다(3절).

## 1. 파일

| 파일 | 대체하는 원본 | 입력 → 출력 | NPU 지연¹ | 정확도² |
|---|---|---|---|---|
| `face_detector_w8a8.tflite` | `face_detector.tflite` | `input` [1,128,128,3] → `regressors` [1,896,16], `classificators` [1,896,1] | 0.65 ms | 검출 일치 100%, 박스 IoU 0.94 |
| `face_landmarks_detector_w8a8.tflite` | `face_landmarks_detector.tflite` | `input_12` [1,256,256,3] → `Identity` [1,1,1,1434], `Identity_1` [1,1,1,1], `Identity_2` [1,1] | 1.5 ms | NME 3.8%, 눈 윤곽 5.5 px |
| `face_blendshapes_mixer_int8.tflite` | `face_blendshapes.tflite` | `normalized_points` [1,146,2] → [52] | 0.75 ms | 52개 점수 평균 차 0.012 |

¹ 4절의 `benchmark_model` 명령으로 잰 평균이다. 파이프라인 안에서 invoke만 잰 중앙값은 0.38 / 1.1 / 0.90 ms다.
² CPU float 원본 대비 값이다(my_video 1,627프레임). NME는 478점의 평균 오차를 두 눈 바깥 꼬리 사이 거리로 나눈 비율이다.

`face_landmarks_detector_w8a8.tflite`는 정확도 비교에만 쓰고 제출본에는 넣지 않았다(데모는 float landmark를 GPU에서 돌린다).

sha256 앞 12자: detector `c8946227d126`, landmarks `78d8be197cb6`, blendshapes `582f55ae68a5`

## 2. NPU로 로드하기 (Python)

먼저 venv에 `pip install ai-edge-litert`를 설치한다(보드의 Python 3.12에서 확인). `tflite_runtime.interpreter`도 API가 같다.

```python
import numpy as np
from ai_edge_litert.interpreter import Interpreter, load_delegate

def load_npu(path):  # delegate는 모델마다 하나씩 만든다
    npu = load_delegate("libQnnTFLiteDelegate.so",
                        {"backend_type": "htp", "htp_performance_mode": "2"})  # 2 = burst
    it = Interpreter(model_path=path, experimental_delegates=[npu])
    it.allocate_tensors()
    return it

def run(it, x):  # 출력은 원본과 같은 순서의 list다
    it.set_tensor(it.get_input_details()[0]["index"], np.asarray(x, np.float32))
    it.invoke()
    return [it.get_tensor(o["index"]) for o in it.get_output_details()]

det = load_npu("face_detector_w8a8.tflite")
lmk = load_npu("face_landmarks_detector_w8a8.tflite")
bsh = load_npu("face_blendshapes_mixer_int8.tflite")

regressors, classificators = run(det, det_input)  # 원본과 같은 전처리: RGB -1~1, letterbox
landmarks, presence, _ = run(lmk, face_crop)      # 원본과 같은 전처리: RGB 0~1, 회전 정렬한 얼굴 crop
```

- 로드할 때 모델마다 0.4~0.9 s가 걸린다(HTP 그래프 준비). 이때 QNN 로그가 많이 찍히는데 무시해도 된다. 프로그램 시작 시 한 번만 로드한다.
- C++ 등 다른 런타임에서는 `/usr/lib/libQnnTFLiteDelegate.so`를 external delegate로 붙이고 같은 옵션을 준다.

## 3. blendshape 입력 (원본과 다른 점)

원본 모델은 맨 앞에서 좌표를 정규화한다(중심을 빼고 평균 거리로 나눔). int8로는 픽셀 좌표(0~1280)를 정밀하게 표현할 수 없어서, 이 정규화 단계를 모델에서 떼어 CPU에서 하도록 바꿨다. 원본에 넣던 146점을 아래처럼 정규화해서 넣으면 된다. 출력 [52]의 의미와 순서는 원본과 같다.

```python
p = landmarks_px[BLENDSHAPE_IDX, :2][None].astype(np.float32)  # [1,146,2], 원본에 넣던 프레임 픽셀 (x, y)
c = p - p.mean(axis=1, keepdims=True)
x = c / np.linalg.norm(c, axis=-1, keepdims=True).mean(axis=1, keepdims=True)
scores = run(bsh, x)[0]  # [52]
```

x와 y는 같은 단위(픽셀)여야 한다. 폭과 높이로 각각 나눈 0~1 좌표를 넣으면 가로세로 비율이 틀어진다.

## 4. NPU에서 도는지 확인 (보드에서)

```bash
benchmark_model --graph=face_landmarks_detector_w8a8.tflite \
  --external_delegate_path=/usr/lib/libQnnTFLiteDelegate.so \
  --external_delegate_options='backend_type:htp;htp_performance_mode:2' \
  --enable_op_profiling=false --num_runs=500
```

로그에 `Replacing 227 out of 227 node(s) with delegate (TfLiteQnnDelegate) node, yielding 1 partitions`처럼 전체 노드가 위임됐다고 나오면 된다. 노드 수는 detector 78개, blendshape 128개다.

## 5. 주의

- **landmark 눈 주변 정밀도**: NPU 버전은 눈 윤곽과 홍채 중심이 float보다 4~6 px 어긋난다. 그래서 EAR(눈 감김)과 시선은 GPU float 모델로 계산하거나, NPU 출력에 맞춰 임계값을 다시 정해야 한다. float 기준 임계값을 그대로 쓰면 안 된다.
- **blendshape float 모델을 GPU에서 돌릴 때**: QNN GPU를 fp16 정밀도로 쓰면 입력과 상관없이 같은 값이 나온다. fp32 정밀도나 CPU를 쓴다. 이 NPU 파일은 해당되지 않는다.
- **face_attrib_net**: 기존 `face_attrib_net_w8a8.tflite`를 그대로 쓴다(이 zip에는 없음).
