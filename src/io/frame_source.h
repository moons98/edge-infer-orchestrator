#pragma once

#include <memory>
#include <string>

#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>

namespace dms {

// Frames plus a source timestamp in seconds. Everything downstream (rate gating,
// eye-state timers) runs on this clock, so a video file replays deterministically
// even if processing is slower than real time.
//
// spec:
//   cam[:N]          MIPI camera N via qtiqmmfsrc (GStreamer); fps <= 0 lets the camera choose
//   usb[:/dev/videoN] UVC webcam via V4L2, MJPEG frames decoded here (default /dev/video2)
//   gst:<pipeline>   any GStreamer pipeline ending in appsink
//   *.jpg|*.png      still image, repeated at `fps`
//   anything else    video file
class FrameSource {
public:
    static std::unique_ptr<FrameSource> open(const std::string& spec, int width, int height, int fps);

    bool read(cv::Mat& bgr, double& t);
    bool is_live() const { return live_; }
    int fps() const { return fps_; }  // nominal source rate
    const std::string& description() const { return desc_; }

private:
    cv::VideoCapture cap_;
    cv::Mat still_;
    bool mjpeg_ = false;  // cap_ returns raw JPEG bytes; decode in read()
    int fps_ = 30;
    long frame_idx_ = 0;
    double last_file_t_ = -1;  // video files: previous frame's timestamp
    bool live_ = false;
    double t0_ = -1;
    std::string desc_;
};

}  // namespace dms
