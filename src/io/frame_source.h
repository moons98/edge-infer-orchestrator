#pragma once

#include <cstdio>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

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
//   *.mjpeg          raw webcam recording (record()), replayed on its recorded timestamps
//   anything else    video file
// UVC webcam controls (usb source only). The C920 left on auto exposure / white balance /
// continuous focus skipped 2-3 frames every 0.6 s (26.7 fps); with all of them fixed it held
// 30.1 fps with no gap over 2 x 60 s.
struct CameraControls {
    int manual = 1;          // 0 = leave the camera on its automatic settings
    int exposure = 250;      // exposure_time_absolute, 100 us units; the C920 rounds to its own steps (250 -> 156)
    int gain = 64;           // 0..255
    int fixed_white_balance = 1;
    int fixed_focus = 1;     // continuous autofocus off, focus stays where it is
};

class FrameSource {
public:
    static std::unique_ptr<FrameSource> open(const std::string& spec, int width, int height, int fps,
                                             const CameraControls& controls = {});
    ~FrameSource();

    // Saves every frame read from now on exactly as the webcam sent it (MJPEG bytes, no
    // re-encoding) to `path`, plus `path`.ts.csv with each frame's timestamp, so the recording
    // replays on the same clock the live run judged with. USB webcam only; false otherwise.
    bool record(const std::string& path);
    // Files: start over at the end, timestamps continuing (long runs, a demo playing a clip).
    void set_loop(bool on) { loop_ = on; }
    long recorded() const { return rec_frames_; }

    bool read(cv::Mat& bgr, double& t);
    // Decode time of the last read() in ms; -1 when it cannot be told apart from waiting for the
    // frame (live gst / MIPI, where the read blocks until the camera delivers).
    double last_decode_ms() const { return decode_ms_; }
    bool is_live() const { return live_; }
    int fps() const { return fps_; }  // nominal source rate
    const std::string& description() const { return desc_; }

private:
    cv::VideoCapture cap_;
    cv::Mat still_;
    bool mjpeg_ = false;  // cap_ returns raw JPEG bytes; decode in read()
    double decode_ms_ = -1;
    CameraControls controls_;
    bool controls_pending_ = false;  // re-apply once streaming (the stream start resets them)
    void apply_controls();
    int fps_ = 30;
    long frame_idx_ = 0;
    double last_file_t_ = -1;  // video files: previous frame's timestamp
    bool loop_ = false;
    double loop_offset_ = 0;   // --loop: added to file timestamps after each pass
    // *.mjpeg replay: the raw stream and its index (timestamp, byte range per frame)
    struct RawFrame { double t; long offset, size; };
    std::ifstream raw_in_;
    std::vector<RawFrame> raw_index_;
    // record(): raw stream + index being written
    FILE* rec_ = nullptr;
    FILE* rec_ts_ = nullptr;
    long rec_offset_ = 0, rec_frames_ = 0;
    bool live_ = false;
    double t0_ = -1;
    std::string desc_;
};

}  // namespace dms
