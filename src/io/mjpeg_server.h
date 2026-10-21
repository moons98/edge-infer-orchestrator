#pragma once

#include <condition_variable>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/core.hpp>

namespace dms {

// The overlay as MJPEG over HTTP, for when there is no monitor on the board:
//   http://<board>:<port>/        page with the stream and buttons for the display keys
//   http://<board>:<port>/stream  multipart/x-mixed-replace JPEG stream
//   http://<board>:<port>/key?d   one key press, read by the main loop through poll_key()
// JPEG encoding and sending run on their own thread. push() never waits: a frame arriving while
// the previous one is still being encoded or sent is skipped, and nothing is encoded while no
// one is watching.
class MjpegServer {
public:
    MjpegServer(int port, int quality = 80);
    ~MjpegServer();
    MjpegServer(const MjpegServer&) = delete;
    MjpegServer& operator=(const MjpegServer&) = delete;

    void push(const cv::Mat& bgr);  // copies the frame
    int poll_key();                 // next key pressed in the browser, -1 = none
    int port() const { return port_; }
    long sent() const;
    long skipped() const;

private:
    void accept_loop();
    void send_loop();
    void handle(int fd);

    int port_, quality_;
    int listen_fd_ = -1;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::vector<int> clients_;  // sockets receiving /stream
    std::deque<int> keys_;
    cv::Mat slot_;
    bool has_ = false, stop_ = false;
    long sent_ = 0, skipped_ = 0;
    std::thread accept_th_, send_th_;
};

}  // namespace dms
