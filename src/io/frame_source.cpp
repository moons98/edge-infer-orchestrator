#include "io/frame_source.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>

#include <vector>

#include <opencv2/imgcodecs.hpp>

namespace dms {

namespace {

bool ends_with(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// First USB camera: a /sys/class/video4linux node on a USB device with index 0 (a UVC camera's
// second node is metadata). /dev/video0 when there is none (the open then reports the error).
std::string first_usb_camera() {
    namespace fs = std::filesystem;
    std::vector<std::string> found;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator("/sys/class/video4linux", ec)) {
        const std::string dev = fs::canonical(e.path() / "device", ec).string();
        if (ec || dev.find("/usb") == std::string::npos) continue;
        std::ifstream idx(e.path() / "index");
        int i = -1;
        if (idx >> i && i == 0) found.push_back(e.path().filename().string());
    }
    if (found.empty()) return "/dev/video0";
    // videoN in number order (directory order is arbitrary)
    std::sort(found.begin(), found.end(), [](const std::string& a, const std::string& b) {
        return a.size() != b.size() ? a.size() < b.size() : a < b;
    });
    return "/dev/" + found.front();
}

}  // namespace

std::unique_ptr<FrameSource> FrameSource::open(const std::string& spec, int width, int height, int fps,
                                               const CameraControls& controls) {
    auto src = std::unique_ptr<FrameSource>(new FrameSource());
    src->fps_ = fps > 0 ? fps : 30;

    if (spec == "cam" || spec.rfind("cam:", 0) == 0) {
        const std::string id = spec == "cam" ? "0" : spec.substr(4);
        // fps <= 0: let the camera pick. The Rubik Pi IMX708 config only offers 14 fps and
        // rejects any other fixed framerate at link time.
        if (fps <= 0) src->fps_ = 14;
        const std::string rate = fps > 0 ? ",framerate=" + std::to_string(fps) + "/1" : "";
        // drop=true + max-buffers=1: always hand out the newest frame, never queue stale ones.
        const std::string pipe = "qtiqmmfsrc camera=" + id + " ! video/x-raw,format=NV12,width=" + std::to_string(width) +
                                 ",height=" + std::to_string(height) + rate +
                                 " ! videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1 sync=false";
        src->cap_.open(pipe, cv::CAP_GSTREAMER);
        src->live_ = true;
        src->desc_ = "camera " + id + " " + std::to_string(width) + "x" + std::to_string(height) + "@" +
                     (fps > 0 ? std::to_string(fps) : "auto");
    } else if (spec == "usb" || spec.rfind("usb:", 0) == 0) {
        const std::string dev = spec == "usb" ? first_usb_camera() : spec.substr(4);
        // Grab raw MJPEG and decode ourselves: 7.3 ms/frame at 720p vs ~19 ms when OpenCV's
        // V4L2 backend converts (measured on the board, C920).
        src->cap_.open(dev, cv::CAP_V4L2);
        if (!src->cap_.isOpened()) throw std::runtime_error("cannot open webcam " + dev + " (CAM=/dev/videoN or --source usb:/dev/videoN picks another)");
        const int want_fps = fps > 0 ? fps : 30;
        src->cap_.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'));
        src->cap_.set(cv::CAP_PROP_FRAME_WIDTH, width);
        src->cap_.set(cv::CAP_PROP_FRAME_HEIGHT, height);
        src->cap_.set(cv::CAP_PROP_FPS, want_fps);
        // Again: a size change can renegotiate the format (C920 at 640x480 came back as YUYV).
        src->cap_.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'));
        // What the camera agreed to: a webcam without MJPEG (or without this size / rate) picks
        // the nearest mode it has instead.
        const int fourcc = static_cast<int>(src->cap_.get(cv::CAP_PROP_FOURCC));
        const int got_w = static_cast<int>(src->cap_.get(cv::CAP_PROP_FRAME_WIDTH));
        const int got_h = static_cast<int>(src->cap_.get(cv::CAP_PROP_FRAME_HEIGHT));
        const double got_fps = src->cap_.get(cv::CAP_PROP_FPS);
        const char cc[5] = {static_cast<char>(fourcc & 0xff), static_cast<char>((fourcc >> 8) & 0xff),
                            static_cast<char>((fourcc >> 16) & 0xff), static_cast<char>((fourcc >> 24) & 0xff), 0};
        src->mjpeg_ = fourcc == cv::VideoWriter::fourcc('M', 'J', 'P', 'G');
        if (!src->mjpeg_) {
            // OpenCV converts to BGR instead (slower, ~19 ms/frame at 720p on this board).
            src->cap_.set(cv::CAP_PROP_CONVERT_RGB, 1);
            std::printf("warning: webcam gives %s, not MJPEG: OpenCV converts each frame (slower)\n", cc);
        } else {
            src->cap_.set(cv::CAP_PROP_CONVERT_RGB, 0);
        }
        if (got_w != width || got_h != height || (got_fps > 0 && got_fps + 0.5 < want_fps))
            std::printf("warning: webcam runs at %dx%d %.0f fps, not %dx%d %d fps (alerts keep their timing; blink counts"
                        " get less accurate below 30 fps)\n",
                        got_w, got_h, got_fps, width, height, want_fps);
        src->cap_.set(cv::CAP_PROP_BUFFERSIZE, 1);
        src->controls_ = controls;
        src->controls_pending_ = controls.manual != 0;
        src->apply_controls();
        src->live_ = true;
        src->fps_ = got_fps > 0 ? static_cast<int>(got_fps + 0.5) : want_fps;
        src->desc_ = "usb " + dev + " " + cc + " " + std::to_string(got_w) + "x" + std::to_string(got_h) +
                     (controls.manual ? " fixed exposure / gain / white balance / focus" : " auto exposure");
    } else if (spec.rfind("gst:", 0) == 0) {
        src->cap_.open(spec.substr(4), cv::CAP_GSTREAMER);
        src->live_ = true;
        src->desc_ = spec;
    } else if (ends_with(spec, ".mjpeg")) {
        // Our own raw recording: byte ranges and timestamps come from the index, not a container.
        std::ifstream idx(spec + ".ts.csv");
        if (!idx) throw std::runtime_error("cannot read " + spec + ".ts.csv (index written by --record)");
        std::string line;
        std::getline(idx, line);  // header
        while (std::getline(idx, line)) {
            long seq, offset, size;
            double t;
            if (std::sscanf(line.c_str(), "%ld,%lf,%ld,%ld", &seq, &t, &offset, &size) == 4)
                src->raw_index_.push_back({t, offset, size});
        }
        src->raw_in_.open(spec, std::ios::binary);
        if (!src->raw_in_ || src->raw_index_.empty()) throw std::runtime_error("cannot read raw recording " + spec);
        const auto& ix = src->raw_index_;
        if (ix.size() > 10 && ix.back().t > ix.front().t)
            src->fps_ = static_cast<int>((ix.size() - 1) / (ix.back().t - ix.front().t) + 0.5);
        src->desc_ = "raw recording " + spec + " (" + std::to_string(ix.size()) + " frames)";
        return src;
    } else if (ends_with(spec, ".jpg") || ends_with(spec, ".jpeg") || ends_with(spec, ".png")) {
        src->still_ = cv::imread(spec, cv::IMREAD_COLOR);
        if (src->still_.empty()) throw std::runtime_error("cannot read image " + spec);
        src->desc_ = "image " + spec + " @" + std::to_string(fps) + "fps";
        return src;
    } else {
        src->cap_.open(spec);
        const double f = src->cap_.get(cv::CAP_PROP_FPS);
        if (f > 0) src->fps_ = static_cast<int>(f + 0.5);
        // The header rate can be wrong (ffmpeg's v4l2 copy of a 30 fps webcam says 60): estimate it
        // from the first frames' timestamps instead.
        cv::VideoCapture probe(spec);
        double t_first = -1, t_last = -1;
        int n = 0;
        for (; n < 60 && probe.grab(); ++n) {
            const double ms = probe.get(cv::CAP_PROP_POS_MSEC);
            if (n == 0) t_first = ms;
            t_last = ms;
        }
        if (n > 10 && t_last > t_first) src->fps_ = static_cast<int>((n - 1) * 1000.0 / (t_last - t_first) + 0.5);
        src->desc_ = "video " + spec;
    }
    if (!src->cap_.isOpened()) throw std::runtime_error("cannot open source: " + spec);
    return src;
}

FrameSource::~FrameSource() {
    if (rec_) std::fclose(rec_);
    if (rec_ts_) std::fclose(rec_ts_);
}

bool FrameSource::record(const std::string& path) {
    if (!mjpeg_) return false;
    rec_ = std::fopen(path.c_str(), "wb");
    rec_ts_ = std::fopen((path + ".ts.csv").c_str(), "w");
    if (!rec_ || !rec_ts_) {
        if (rec_) std::fclose(rec_);
        if (rec_ts_) std::fclose(rec_ts_);
        rec_ = rec_ts_ = nullptr;
        throw std::runtime_error("cannot write " + path);
    }
    std::fprintf(rec_ts_, "seq,t,offset,size\n");
    return true;
}

void FrameSource::apply_controls() {
    if (!controls_.manual) return;
    // Manual mode first: an exposure value written while still on auto is ignored.
    cap_.set(cv::CAP_PROP_AUTO_EXPOSURE, 1);  // V4L2_EXPOSURE_MANUAL
    cap_.set(cv::CAP_PROP_EXPOSURE, controls_.exposure);
    cap_.set(cv::CAP_PROP_GAIN, controls_.gain);
    if (controls_.fixed_white_balance) cap_.set(cv::CAP_PROP_AUTO_WB, 0);
    if (controls_.fixed_focus) cap_.set(cv::CAP_PROP_AUTOFOCUS, 0);
}

bool FrameSource::read(cv::Mat& bgr, double& t) {
    if (!still_.empty()) {
        bgr = still_.clone();
        t = static_cast<double>(frame_idx_++) / fps_;
        return true;
    }
    if (!raw_index_.empty()) {
        const long n = static_cast<long>(raw_index_.size());
        if (frame_idx_ >= n && !loop_) return false;
        const long i = frame_idx_ % n;
        if (i == 0 && frame_idx_ > 0) loop_offset_ += raw_index_.back().t - raw_index_.front().t + 1.0 / fps_;
        const RawFrame& f = raw_index_[i];
        std::vector<uchar> buf(f.size);
        raw_in_.seekg(f.offset);
        if (!raw_in_.read(reinterpret_cast<char*>(buf.data()), f.size)) return false;
        const double d0 = now_s();
        bgr = cv::imdecode(buf, cv::IMREAD_COLOR);
        decode_ms_ = (now_s() - d0) * 1e3;
        if (bgr.empty()) return false;
        t = f.t + loop_offset_;
        ++frame_idx_;
        return true;
    }
    cv::Mat raw;
    if (mjpeg_) {
        if (!cap_.read(raw) || raw.empty()) return false;
        if (controls_pending_) {
            // OpenCV starts the stream on the first read, which put the C920 back on its own
            // exposure (read back 77 / gain 9 instead of 250 / 64, and frames skipped again).
            controls_pending_ = false;
            apply_controls();
            std::printf("camera: exposure %d gain %d auto_wb %d autofocus %d\n", static_cast<int>(cap_.get(cv::CAP_PROP_EXPOSURE)),
                        static_cast<int>(cap_.get(cv::CAP_PROP_GAIN)), static_cast<int>(cap_.get(cv::CAP_PROP_AUTO_WB)),
                        static_cast<int>(cap_.get(cv::CAP_PROP_AUTOFOCUS)));
        }
        const double d0 = now_s();
        bgr = cv::imdecode(raw, cv::IMREAD_COLOR);
        decode_ms_ = (now_s() - d0) * 1e3;
        if (bgr.empty()) return false;
    } else {
        const double d0 = now_s();
        const bool first_read = controls_pending_;
        if (!cap_.read(bgr) || bgr.empty()) {
            if (!loop_ || live_ || frame_idx_ == 0) return false;
            // Next pass starts one frame after the last one.
            cap_.set(cv::CAP_PROP_POS_FRAMES, 0);
            if (!cap_.read(bgr) || bgr.empty()) return false;
            loop_offset_ = last_file_t_ + 1.0 / fps_;
        }
        if (first_read) {  // a webcam without MJPEG: same re-apply as above, after the stream starts
            controls_pending_ = false;
            apply_controls();
        }
        // A file decodes inside read(); a live gst source also waits there for the camera.
        decode_ms_ = live_ ? -1 : (now_s() - d0) * 1e3;
    }
    if (live_) {
        const double n = now_s();
        if (t0_ < 0) t0_ = n;
        t = n - t0_;
        if (rec_) {
            // On the capture thread, before any frame is dropped: the recording holds every frame
            // the camera delivered. ~100 KB/frame into the page cache, well under a millisecond.
            const long size = static_cast<long>(raw.total() * raw.elemSize());
            std::fwrite(raw.data, 1, size, rec_);
            std::fprintf(rec_ts_, "%ld,%.9f,%ld,%ld\n", frame_idx_, t, rec_offset_, size);
            rec_offset_ += size;
            ++rec_frames_;
        }
    } else {
        // The frame's own timestamp, so a recording replays with the camera's real timing (gaps
        // where it skipped frames included). If it is missing or goes backwards, one frame period
        // after the previous frame. --loop: each pass continues where the last one ended.
        const double ms = cap_.get(cv::CAP_PROP_POS_MSEC);
        const double ft = ms >= 0 ? loop_offset_ + ms / 1000.0 : -1;
        const double next = last_file_t_ < 0 ? 0 : last_file_t_ + 1.0 / fps_;
        t = ft >= 0 && ft > last_file_t_ ? ft : next;
        last_file_t_ = t;
    }
    ++frame_idx_;
    return true;
}

}  // namespace dms
