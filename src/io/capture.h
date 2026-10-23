#pragma once

#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>

#include <opencv2/core.hpp>

#include "io/frame_source.h"
#include "orch/affinity.h"
#include "orch/mailbox.h"

namespace dms {

struct Frame {
    cv::Mat bgr, rgb;  // rgb feeds the models, bgr is drawn on
    double t = 0;      // source clock, seconds (capture time for live sources)
    long seq = -1;     // capture order, gaps = frames dropped before processing
    double wall = 0;   // steady-clock seconds when the frame was ready (decoded)
    double decode_ms = -1, rgb_ms = 0;  // capture-thread work before `wall` (-1 = not measurable)
    Stamp stamp() const { return {t, seq, wall}; }
};

// Reads and decodes frames on its own thread so a slow processing step does not slow the camera.
//   latest_only = true  (live camera, or a file paced in real time): keep only the newest frame;
//                       a frame replaced before anyone took it counts as dropped.
//   latest_only = false (file as fast as possible): decode one frame ahead, never drop, so
//                       results are the same on every run.
// With `realtime`, a non-live source is paced at its nominal fps (simulates a camera).
// on_frame (live): called on the capture thread after each new frame is in the slot, so the
// consumer can come and take it (try_next) instead of a thread blocking in next().
class CaptureThread {
public:
    CaptureThread(std::unique_ptr<FrameSource> src, bool realtime, Placement place = {},
                  std::function<void()> on_frame = {});
    std::string place_error() const;  // "" = applied (or nothing to apply); set once the thread started
    ~CaptureThread();
    CaptureThread(const CaptureThread&) = delete;
    CaptureThread& operator=(const CaptureThread&) = delete;

    // Blocks until a frame newer than the last one returned is ready. False at end of stream.
    bool next(Frame& out);
    // Takes the waiting frame if there is one; never blocks.
    bool try_next(Frame& out);
    bool done() const;  // end of stream and nothing left to take
    void stop();

    const FrameSource& source() const { return *src_; }
    long captured() const;
    long dropped() const;

private:
    void run();

    std::unique_ptr<FrameSource> src_;
    const bool latest_only_, pace_;
    const Placement place_;
    const std::function<void()> on_frame_;
    std::string place_err_;
    std::thread th_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    Frame slot_;
    bool has_ = false, eof_ = false, stop_ = false;
    long captured_ = 0, dropped_ = 0;
};

}  // namespace dms
