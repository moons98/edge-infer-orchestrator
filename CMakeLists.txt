cmake_minimum_required(VERSION 3.16)
project(dms_orchestrator CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers)
# OpenCV's libavutil wants versioned OpenCL symbols (clX@OPENCL_1.0), but the board's
# Adreno libOpenCL.so.1 is unversioned. Fine at runtime; only the link-time check of
# indirect deps fails.
add_link_options(-Wl,--allow-shlib-undefined)

# ON: only the judgement logic, workers and their unit tests, which build anywhere (no OpenCV,
# TFLite or QNN). On a workstation: cmake -S . -B build-logic -DDMS_LOGIC_ONLY=ON
option(DMS_LOGIC_ONLY "Build only dms_logic and the unit tests" OFF)

find_package(Threads REQUIRED)

# Logic that does not depend on TFLite/OpenCV, testable on any machine.
add_library(dms_logic STATIC
  src/dms/eye_state.cpp
  src/dms/gaze_zone.cpp
  src/dms/alerts.cpp
  src/dms/dms_monitor.cpp
  src/orch/worker.cpp
  src/orch/trace.cpp
  src/orch/model_stat.cpp
  src/orch/affinity.cpp)
target_include_directories(dms_logic PUBLIC src)
target_link_libraries(dms_logic PUBLIC Threads::Threads)

add_executable(test_eye_state tests/test_eye_state.cpp)
target_link_libraries(test_eye_state PRIVATE dms_logic)

add_executable(test_dms tests/test_dms.cpp)
target_link_libraries(test_dms PRIVATE dms_logic)

add_executable(test_orch tests/test_orch.cpp)
target_link_libraries(test_orch PRIVATE dms_logic)

if(DMS_LOGIC_ONLY)
  return()
endif()

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs videoio highgui calib3d)
# Board packages: libtensorflow-lite-qcom-dev, libqnn-dev (QnnTFLiteDelegate.h).
find_library(TFLITE_C tensorflowlite_c REQUIRED)
find_library(QNN_TFLITE_DELEGATE QnnTFLiteDelegate PATHS /usr/lib REQUIRED)

add_library(dms_core STATIC
  src/infer/tflite_model.cpp
  src/models/geometry.cpp
  src/models/face_models.cpp
  src/models/head_pose.cpp
  src/io/frame_source.cpp
  src/io/capture.cpp
  src/io/recorder.cpp
  src/io/mjpeg_server.cpp
  src/app/config.cpp
  src/orch/pipeline.cpp
  src/ui/overlay.cpp)
target_include_directories(dms_core PUBLIC src ${OpenCV_INCLUDE_DIRS})
target_link_libraries(dms_core PUBLIC dms_logic Threads::Threads ${OpenCV_LIBS} ${TFLITE_C} ${QNN_TFLITE_DELEGATE})

add_executable(dms src/main.cpp)
target_link_libraries(dms PRIVATE dms_core)
