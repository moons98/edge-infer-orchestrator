#pragma once

#include <mutex>
#include <optional>

namespace dms {

// Identity of the frame a result was computed from.
struct Stamp {
    double t = 0;     // source clock
    long seq = -1;    // capture sequence number
    double wall = 0;  // steady-clock seconds when the frame was ready (age = now - wall)
};

// A result plus the frame it came from.
template <class T>
struct Stamped {
    T value;
    double frame_t = 0;     // source clock of the input frame
    long seq = -1;          // capture sequence number of the input frame
    double frame_wall = 0;  // steady-clock seconds when the input frame was ready
    double done_wall = 0;   // steady-clock seconds when the result was published
};

// Latest-value box: one writer stage publishes, any thread reads the newest copy without
// waiting (sample-and-hold). Older values are simply overwritten.
template <class T>
class Mailbox {
public:
    void put(T v, const Stamp& from, double done_wall) {
        std::lock_guard<std::mutex> lk(mu_);
        box_ = Stamped<T>{std::move(v), from.t, from.seq, from.wall, done_wall};
    }
    std::optional<Stamped<T>> get() const {
        std::lock_guard<std::mutex> lk(mu_);
        return box_;
    }
    void clear() {
        std::lock_guard<std::mutex> lk(mu_);
        box_.reset();
    }

private:
    mutable std::mutex mu_;
    std::optional<Stamped<T>> box_;
};

}  // namespace dms
