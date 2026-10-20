#include "orch/worker.h"

#include <cstdio>
#include <exception>
#include <future>

namespace dms {

Worker::Worker(std::string name) : name_(std::move(name)), th_(&Worker::loop, this) {}

Worker::~Worker() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    th_.join();
}

void Worker::post(std::function<void()> job) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        q_.push_back(std::move(job));
    }
    cv_.notify_all();
}

bool Worker::try_post(std::function<void()> job) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (busy_ || !q_.empty()) return false;
        q_.push_back(std::move(job));
    }
    cv_.notify_all();
    return true;
}

void Worker::run_sync(const std::function<void()>& job) {
    if (on_this_thread()) {
        job();
        return;
    }
    std::promise<void> done;
    post([&] {
        try {
            job();
            done.set_value();
        } catch (...) {
            done.set_exception(std::current_exception());
        }
    });
    done.get_future().get();  // rethrows the job's exception here
}

void Worker::wait_idle() {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return !busy_ && q_.empty(); });
}

void Worker::loop() {
    std::unique_lock<std::mutex> lk(mu_);
    for (;;) {
        cv_.wait(lk, [&] { return stop_ || !q_.empty(); });
        if (q_.empty()) return;  // stop_ and drained
        auto job = std::move(q_.front());
        q_.pop_front();
        busy_ = true;
        lk.unlock();
        try {
            job();
        } catch (const std::exception& e) {  // run_sync jobs rethrow to their caller; posted jobs can only log
            std::fprintf(stderr, "worker %s: %s\n", name_.c_str(), e.what());
        }
        lk.lock();
        busy_ = false;
        cv_.notify_all();  // wake wait_idle()
    }
}

}  // namespace dms
