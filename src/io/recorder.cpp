#include "io/recorder.h"

#include "orch/affinity.h"

#include <cstdio>

namespace dms {

Recorder::Recorder(std::string path, double fps, bool blocking)
    : path_(std::move(path)), fps_(fps), blocking_(blocking), th_(&Recorder::run, this) {}

Recorder::~Recorder() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    th_.join();
}

void Recorder::push(const cv::Mat& bgr) {
    std::unique_lock<std::mutex> lk(mu_);
    if (failed_) return;
    if (has_) {
        if (!blocking_) {
            ++skipped_;
            return;
        }
        cv_.wait(lk, [&] { return !has_; });
    }
    bgr.copyTo(slot_);
    has_ = true;
    lk.unlock();
    cv_.notify_all();
}

void Recorder::run() {
    name_this_thread("recorder");
    cv::Mat f;
    for (;;) {
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return has_ || stop_; });
            if (!has_) break;  // stopped and drained
            cv::swap(f, slot_);
        }
        if (!writer_.isOpened() && !writer_.open(path_, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'), fps_, f.size())) {
            std::fprintf(stderr, "recorder: cannot write %s, recording off\n", path_.c_str());
            std::lock_guard<std::mutex> lk(mu_);
            failed_ = true;
            has_ = false;
            cv_.notify_all();
            return;
        }
        writer_.write(f);
        {
            std::lock_guard<std::mutex> lk(mu_);
            has_ = false;  // only now: in blocking mode push() waits for the encode to finish
            ++written_;
        }
        cv_.notify_all();
    }
    writer_.release();
}

long Recorder::written() const {
    std::lock_guard<std::mutex> lk(mu_);
    return written_;
}

long Recorder::skipped() const {
    std::lock_guard<std::mutex> lk(mu_);
    return skipped_;
}

}  // namespace dms
