#include "infer/tflite_model.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <sstream>
#include <stdexcept>

#include <QNN/TFLiteDelegate/QnnTFLiteDelegate.h>
#include <tensorflow/lite/c/c_api.h>
#include <tensorflow/lite/delegates/gpu/delegate.h>
#include <tensorflow/lite/delegates/xnnpack/xnnpack_delegate.h>

namespace dms {

const char* to_string(Device d) {
    switch (d) {
        case Device::CPU: return "CPU";
        case Device::GPU: return "GPU";
        case Device::QNN_GPU: return "QNN-GPU";
        case Device::HTP: return "HTP";
    }
    return "?";
}

Device device_from_string(const std::string& s) {
    if (s == "cpu") return Device::CPU;
    if (s == "gpu") return Device::GPU;
    if (s == "qnn_gpu") return Device::QNN_GPU;
    if (s == "htp") return Device::HTP;
    throw std::invalid_argument("unknown device: " + s + " (cpu|gpu|qnn_gpu|htp)");
}

namespace {

std::string g_cache_dir;

// Stable per file + device: a changed model file gets a new token, so a stale cache is never used.
std::string cache_token(const std::string& path, Device d) {
    namespace fs = std::filesystem;
    std::string tok = fs::path(path).stem().string() + "_" + to_string(d) + "_" + std::to_string(fs::file_size(path)) + "_" +
                      std::to_string(fs::last_write_time(path).time_since_epoch().count());
    for (char& c : tok)
        if (!std::isalnum(static_cast<unsigned char>(c)) && c != '_') c = '_';
    return tok;
}

void error_reporter(void* user, const char* fmt, va_list args) {
    std::fprintf(stderr, "[tflite %s] ", static_cast<const char*>(user));
    std::vfprintf(stderr, fmt, args);
    std::fputc('\n', stderr);
}

TensorInfo read_info(const TfLiteTensor* t) {
    TensorInfo info;
    info.name = TfLiteTensorName(t);
    info.type = TfLiteTensorType(t);
    for (int i = 0; i < TfLiteTensorNumDims(t); ++i) info.dims.push_back(TfLiteTensorDim(t, i));
    TfLiteQuantizationParams q = TfLiteTensorQuantizationParams(t);
    info.scale = q.scale;
    info.zero_point = q.zero_point;
    info.bytes = TfLiteTensorByteSize(t);
    return info;
}

const char* type_name(int type) {
    switch (type) {
        case kTfLiteFloat32: return "f32";
        case kTfLiteUInt8: return "u8";
        case kTfLiteInt8: return "i8";
        case kTfLiteInt16: return "i16";
        case kTfLiteInt32: return "i32";
        default: return "other";
    }
}

}  // namespace

void TfliteModel::set_cache_dir(const std::string& dir) {
    g_cache_dir = dir;
    if (!dir.empty()) std::filesystem::create_directories(dir);
}

TfliteModel::TfliteModel(const std::string& path, Device device, int cpu_threads)
    : path_(path), device_(device) {
    const auto t0 = std::chrono::steady_clock::now();
    model_ = TfLiteModelCreateFromFile(path.c_str());
    if (!model_) throw std::runtime_error("failed to load model: " + path);

    options_ = TfLiteInterpreterOptionsCreate();
    TfLiteInterpreterOptionsSetNumThreads(options_, cpu_threads);
    TfLiteInterpreterOptionsSetErrorReporter(options_, error_reporter,
                                             const_cast<char*>(to_string(device)));

    switch (device) {
        case Device::CPU: {
            TfLiteXNNPackDelegateOptions o = TfLiteXNNPackDelegateOptionsDefault();
            o.num_threads = cpu_threads;
            delegate_ = TfLiteXNNPackDelegateCreate(&o);
            break;
        }
        case Device::GPU: {
            TfLiteGpuDelegateOptionsV2 o = TfLiteGpuDelegateOptionsV2Default();
            o.is_precision_loss_allowed = 1;  // fp16 compute
            o.inference_preference = TFLITE_GPU_INFERENCE_PREFERENCE_SUSTAINED_SPEED;
            if (!g_cache_dir.empty()) {
                cache_dir_ = g_cache_dir;
                token_ = cache_token(path, device);
                o.experimental_flags |= TFLITE_GPU_EXPERIMENTAL_FLAGS_ENABLE_SERIALIZATION;
                o.serialization_dir = cache_dir_.c_str();
                o.model_token = token_.c_str();
            }
            delegate_ = TfLiteGpuDelegateV2Create(&o);
            break;
        }
        case Device::QNN_GPU:
        case Device::HTP: {
            TfLiteQnnDelegateOptions o = TfLiteQnnDelegateOptionsDefault();
            if (device == Device::HTP) {
                o.backend_type = kHtpBackend;
                o.htp_options.performance_mode = kHtpBurst;
            } else {
                o.backend_type = kGpuBackend;
                o.gpu_options.performance_mode = kGpuHigh;
            }
            o.log_level = kLogLevelWarn;
            if (!g_cache_dir.empty()) {
                cache_dir_ = g_cache_dir;
                token_ = cache_token(path, device);
                o.cache_dir = cache_dir_.c_str();
                o.model_token = token_.c_str();
            }
            delegate_ = TfLiteQnnDelegateCreate(&o);
            break;
        }
    }
    if (!delegate_) throw std::runtime_error(std::string("failed to create delegate ") + to_string(device));
    TfLiteInterpreterOptionsAddDelegate(options_, delegate_);

    interp_ = TfLiteInterpreterCreate(model_, options_);
    if (!interp_) throw std::runtime_error("failed to create interpreter (delegate rejected?): " + path);
    if (TfLiteInterpreterAllocateTensors(interp_) != kTfLiteOk)
        throw std::runtime_error("AllocateTensors failed: " + path);

    for (int i = 0; i < TfLiteInterpreterGetInputTensorCount(interp_); ++i)
        in_info_.push_back(read_info(TfLiteInterpreterGetInputTensor(interp_, i)));
    for (int i = 0; i < TfLiteInterpreterGetOutputTensorCount(interp_); ++i)
        out_info_.push_back(read_info(TfLiteInterpreterGetOutputTensor(interp_, i)));
    init_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

double TfliteModel::warmup(int n) {
    double ms = 0;
    for (int i = 0; i < n; ++i) ms = invoke();  // inputs hold whatever AllocateTensors left; only timing matters
    return ms;
}

TfliteModel::~TfliteModel() {
    // Interpreter must go before its delegate.
    if (interp_) TfLiteInterpreterDelete(interp_);
    if (options_) TfLiteInterpreterOptionsDelete(options_);
    if (delegate_) {
        switch (device_) {
            case Device::CPU: TfLiteXNNPackDelegateDelete(delegate_); break;
            case Device::GPU: TfLiteGpuDelegateV2Delete(delegate_); break;
            case Device::QNN_GPU:
            case Device::HTP: TfLiteQnnDelegateDelete(delegate_); break;
        }
    }
    if (model_) TfLiteModelDelete(model_);
}

int TfliteModel::output_index(const std::string& name) const {
    for (size_t i = 0; i < out_info_.size(); ++i)
        if (out_info_[i].name.find(name) != std::string::npos) return static_cast<int>(i);
    return -1;
}

void TfliteModel::set_input_image(int idx, const cv::Mat& img) {
    TfLiteTensor* t = TfLiteInterpreterGetInputTensor(interp_, idx);
    const TensorInfo& info = in_info_[idx];
    CV_Assert(img.depth() == CV_8U && img.isContinuous());
    const size_t n = img.total() * img.channels();
    if (info.type == kTfLiteUInt8 && info.zero_point == 0 && std::abs(info.scale * 255.f - 1.f) < 1e-2f) {
        CV_Assert(info.bytes == n);
        std::memcpy(TfLiteTensorData(t), img.data, n);
    } else if (info.type == kTfLiteFloat32) {
        CV_Assert(info.bytes == n * sizeof(float));
        auto* dst = static_cast<float*>(TfLiteTensorData(t));
        for (size_t i = 0; i < n; ++i) dst[i] = img.data[i] * (1.f / 255.f);
    } else if (info.type == kTfLiteUInt8 || info.type == kTfLiteInt8) {
        CV_Assert(info.bytes == n);
        auto* dst = static_cast<uint8_t*>(TfLiteTensorData(t));
        const float lo = info.type == kTfLiteUInt8 ? 0.f : -128.f, hi = lo + 255.f;
        for (size_t i = 0; i < n; ++i) {
            float q = std::round(img.data[i] / 255.f / info.scale) + info.zero_point;
            dst[i] = static_cast<uint8_t>(static_cast<int>(std::min(hi, std::max(lo, q))));
        }
    } else {
        throw std::runtime_error("unsupported input type for " + path_);
    }
}

void TfliteModel::set_input_float(int idx, const cv::Mat& img) {
    TfLiteTensor* t = TfLiteInterpreterGetInputTensor(interp_, idx);
    CV_Assert(img.depth() == CV_32F && img.isContinuous());
    CV_Assert(in_info_[idx].type == kTfLiteFloat32 && in_info_[idx].bytes == img.total() * img.elemSize());
    std::memcpy(TfLiteTensorData(t), img.data, in_info_[idx].bytes);
}

double TfliteModel::invoke() {
    auto t0 = std::chrono::steady_clock::now();
    if (TfLiteInterpreterInvoke(interp_) != kTfLiteOk) throw std::runtime_error("invoke failed: " + path_);
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

std::vector<float> TfliteModel::output_float(int idx) const {
    const TfLiteTensor* t = TfLiteInterpreterGetOutputTensor(interp_, idx);
    const TensorInfo& info = out_info_[idx];
    std::vector<float> out;
    switch (info.type) {
        case kTfLiteFloat32: {
            const auto* p = static_cast<const float*>(TfLiteTensorData(t));
            out.assign(p, p + info.bytes / sizeof(float));
            break;
        }
        case kTfLiteUInt8: {
            const auto* p = static_cast<const uint8_t*>(TfLiteTensorData(t));
            out.resize(info.bytes);
            for (size_t i = 0; i < info.bytes; ++i) out[i] = (p[i] - info.zero_point) * info.scale;
            break;
        }
        case kTfLiteInt8: {
            const auto* p = static_cast<const int8_t*>(TfLiteTensorData(t));
            out.resize(info.bytes);
            for (size_t i = 0; i < info.bytes; ++i) out[i] = (p[i] - info.zero_point) * info.scale;
            break;
        }
        case kTfLiteInt16: {
            const auto* p = static_cast<const int16_t*>(TfLiteTensorData(t));
            out.resize(info.bytes / 2);
            for (size_t i = 0; i < out.size(); ++i) out[i] = (p[i] - info.zero_point) * info.scale;
            break;
        }
        default: throw std::runtime_error("unsupported output type for " + path_);
    }
    return out;
}

std::string TfliteModel::describe() const {
    std::ostringstream os;
    os << path_ << " on " << to_string(device_) << "\n";
    auto dump = [&](const char* kind, const std::vector<TensorInfo>& v) {
        for (const auto& t : v) {
            os << "  " << kind << " " << t.name << " [";
            for (size_t i = 0; i < t.dims.size(); ++i) os << (i ? "," : "") << t.dims[i];
            os << "] " << type_name(t.type);
            if (t.scale != 0.f) os << " q=(" << t.scale << "," << t.zero_point << ")";
            os << "\n";
        }
    };
    dump("in ", in_info_);
    dump("out", out_info_);
    return os.str();
}

}  // namespace dms
