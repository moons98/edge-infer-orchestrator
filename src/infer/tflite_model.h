#pragma once

#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

struct TfLiteModel;
struct TfLiteInterpreter;
struct TfLiteInterpreterOptions;
struct TfLiteDelegate;
struct TfLiteTensor;

namespace dms {

// Which accelerator a model runs on. GPU uses the TFLite OpenCL delegate,
// QNN_GPU / HTP use libQnnTFLiteDelegate, CPU uses XNNPACK.
enum class Device { CPU, GPU, QNN_GPU, HTP };

const char* to_string(Device d);
Device device_from_string(const std::string& s);

struct TensorInfo {
    std::string name;
    int type = 0;  // TfLiteType
    std::vector<int> dims;
    float scale = 0.f;
    int zero_point = 0;
    size_t bytes = 0;
};

// One .tflite model bound to one device. Not thread-safe: each instance must be
// used from a single thread at a time (the per-device worker that owns it).
class TfliteModel {
public:
    TfliteModel(const std::string& path, Device device, int cpu_threads = 2);
    ~TfliteModel();
    TfliteModel(const TfliteModel&) = delete;
    TfliteModel& operator=(const TfliteModel&) = delete;

    // Directory for compiled delegate caches (QNN context binary, GPU kernels); "" = no cache.
    // Process-wide, set before creating models. The first run fills it, later runs load from it.
    static void set_cache_dir(const std::string& dir);

    Device device() const { return device_; }
    const std::string& path() const { return path_; }
    double init_ms() const { return init_ms_; }  // load + delegate prepare (compile or cache load)

    // A few dummy invokes so the first real frame does not pay for lazy allocation / clock ramp-up.
    // Returns the time of the last one, ms.
    double warmup(int n = 3);

    const std::vector<TensorInfo>& inputs() const { return in_info_; }
    const std::vector<TensorInfo>& outputs() const { return out_info_; }
    int output_index(const std::string& name) const;  // -1 if not found

    // Copy an image (CV_8UC3 RGB or CV_8UC1) into input `idx`, converting to the
    // tensor's dtype. Image size must already match the tensor's H x W.
    void set_input_image(int idx, const cv::Mat& img);
    // Copy a float image (CV_32FC1/3, values already normalized) into input `idx`.
    void set_input_float(int idx, const cv::Mat& img);

    // Returns invoke wall time in milliseconds.
    double invoke();

    // Dequantized copy of output `idx`.
    std::vector<float> output_float(int idx) const;

    std::string describe() const;

private:
    std::string path_;
    Device device_;
    TfLiteModel* model_ = nullptr;
    TfLiteInterpreterOptions* options_ = nullptr;
    TfLiteDelegate* delegate_ = nullptr;
    TfLiteInterpreter* interp_ = nullptr;
    std::vector<TensorInfo> in_info_, out_info_;
    std::string cache_dir_, token_;  // must outlive the delegate (options keep the pointers)
    double init_ms_ = 0;
};

}  // namespace dms
