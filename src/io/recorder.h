#pragma once

#include <condition_variable>
#include <mutex>
#include <string>
#include <thread>

#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>

namespace dms {

// Writes the overlay video on its own thread: MJPEG encoding is ~18 ms per 720p frame, more
// than all the drawing, so it must not sit on the display thread.
//   blocking = true  (files): push() waits for the previous frame, every frame is written.
//   blocking = false (live) : push() never waits; a frame arriving while one is still being
//                             encoded is skipped (counted).
class Recorder {
public:
    Recorder(std::string path, double fps, bool blocking);
    ~Recorder();
    Recorder(const Recorder&) = delete;
    Recorder& operator=(const Recorder&) = delete;

    void push(const cv::Mat& bgr);  // copies the frame
    long written() const;
    long skipped() const;

private:
    void run();

    std::string path_;
    double fps_;
    bool blocking_;
    cv::VideoWriter writer_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    cv::Mat slot_;
    bool has_ = false, stop_ = false, failed_ = false;
    long written_ = 0, skipped_ = 0;
    std::thread th_;
};

}  // namespace dms
