#pragma once

#include <algorithm>
#include <deque>
#include <optional>
#include <utility>
#include <vector>

namespace dms {

// Median of the last n values seen within max_age_s. For EAR: a one-frame spike (a mesh that
// misread the lids for a frame) is dropped while the start and end of a blink stay where they
// are (one frame later), where a smoothing filter would stretch the blink out. A missing value
// stays missing; values older than max_age_s (a gap) do not take part.
class RecentMedian {
public:
    explicit RecentMedian(int n = 3, double max_age_s = 0.15) : n_(std::max(1, n)), max_age_s_(max_age_s) {}

    std::optional<float> update(double t, std::optional<float> v) {
        while (!win_.empty() && t - win_.front().first > max_age_s_ + 1e-6) win_.pop_front();
        if (!v) return std::nullopt;
        win_.emplace_back(t, *v);
        while (static_cast<int>(win_.size()) > n_) win_.pop_front();
        std::vector<float> s;
        for (const auto& [ts, x] : win_) s.push_back(x);
        std::sort(s.begin(), s.end());
        const size_t m = s.size() / 2;
        return s.size() % 2 ? s[m] : 0.5f * (s[m - 1] + s[m]);
    }
    void reset() { win_.clear(); }

private:
    int n_;
    double max_age_s_;
    std::deque<std::pair<double, float>> win_;
};

}  // namespace dms
