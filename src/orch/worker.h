#pragma once

#include <condition_variable>
#include <deque>
#include <functional>
#include <future>
#include <mutex>
#include <string>
#include <thread>

namespace dms {

// One thread that runs jobs in FIFO order. Each accelerator gets one worker, and every model
// placed on that accelerator is created and invoked only from that worker's thread
// (TFLite interpreters are not thread-safe; the GPU delegate also wants a single thread).
// Jobs on different workers run in parallel; jobs on the same worker never overlap.
class Worker {
public:
    explicit Worker(std::string name);
    ~Worker();
    Worker(const Worker&) = delete;
    Worker& operator=(const Worker&) = delete;

    const std::string& name() const { return name_; }

    void post(std::function<void()> job);
    // Post only if nothing is queued or running. Returns false (job not taken) when busy.
    bool try_post(std::function<void()> job);
    // Run `job` on this worker; the future carries its completion or exception.
    std::future<void> run_async(std::function<void()> job);
    // Run `job` on this worker and wait for it; runs inline when called from this worker.
    void run_sync(const std::function<void()>& job);
    // Wait until the queue is empty and nothing is running.
    void wait_idle();
    bool on_this_thread() const { return std::this_thread::get_id() == th_.get_id(); }

private:
    void loop();

    std::string name_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::function<void()>> q_;
    bool busy_ = false, stop_ = false;
    std::thread th_;
};

}  // namespace dms
