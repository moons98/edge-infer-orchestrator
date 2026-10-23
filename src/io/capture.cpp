#include "io/capture.h"

#include <chrono>

#include <opencv2/imgproc.hpp>

namespace dms {

CaptureThread::CaptureThread(std::unique_ptr<FrameSource> src, bool realtime, Placement place, std::function<void()> on_frame)
    : src_(std::move(src)),
      latest_only_(src_->is_live() || realtime),
      pace_(realtime && !src_->is_live()),
      place_(std::move(place)),
      on_frame_(std::move(on_frame)) {
    th_ = std::thread(&CaptureThread::run, this);
}

CaptureThread::~CaptureThread() { stop(); }

void CaptureThread::stop() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    if (th_.joinable()) th_.join();
}

void CaptureThread::run() {
    name_this_thread("capture");
    using clock = std::chrono::steady_clock;
    {
        std::lock_guard<std::mutex> lk(mu_);
        place_err_ = apply_to_this_thread(place_);
    }
    const auto start = clock::now();
    for (long seq = 0;; ++seq) {
        Frame f;
        if (!src_->read(f.bgr, f.t)) break;
        f.decode_ms = src_->last_decode_ms();
        const auto c0 = clock::now();
        cv::cvtColor(f.bgr, f.rgb, cv::COLOR_BGR2RGB);
        f.rgb_ms = std::chrono::duration<double, std::milli>(clock::now() - c0).count();
        f.seq = seq;
        if (pace_) std::this_thread::sleep_until(start + std::chrono::duration_cast<clock::duration>(std::chrono::duration<double>(f.t)));
        f.wall = std::chrono::duration<double>(clock::now().time_since_epoch()).count();  // after pacing: "arrival"

        std::unique_lock<std::mutex> lk(mu_);
        if (!latest_only_) cv_.wait(lk, [&] { return !has_ || stop_; });
        if (stop_) return;
        if (has_) ++dropped_;
        slot_ = std::move(f);
        has_ = true;
        ++captured_;
        lk.unlock();
        cv_.notify_all();
        if (on_frame_) on_frame_();
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        eof_ = true;
    }
    cv_.notify_all();
    if (on_frame_) on_frame_();  // a consumer waiting for frames learns there are no more
}

bool CaptureThread::next(Frame& out) {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return has_ || eof_ || stop_; });
    if (!has_) return false;
    out = std::move(slot_);
    has_ = false;
    lk.unlock();
    cv_.notify_all();  // file mode: let the reader decode the next frame
    return true;
}

bool CaptureThread::try_next(Frame& out) {
    std::unique_lock<std::mutex> lk(mu_);
    if (!has_) return false;
    out = std::move(slot_);
    has_ = false;
    lk.unlock();
    cv_.notify_all();
    return true;
}

bool CaptureThread::done() const {
    std::lock_guard<std::mutex> lk(mu_);
    return eof_ && !has_;
}

std::string CaptureThread::place_error() const {
    std::lock_guard<std::mutex> lk(mu_);
    return place_err_;
}

long CaptureThread::captured() const {
    std::lock_guard<std::mutex> lk(mu_);
    return captured_;
}

long CaptureThread::dropped() const {
    std::lock_guard<std::mutex> lk(mu_);
    return dropped_;
}

}  // namespace dms
