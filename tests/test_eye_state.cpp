// Synthetic EAR sequences through the eye-state machine. Run: ./build/test_eye_state
#include <cmath>
#include <cstdio>
#include <functional>
#include <optional>

#include "dms/eye_state.h"

using namespace dms;

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++failures;
}

// Feed `ear(t)` at `hz` from t0 to t1.
void feed(EyeStateMachine& m, double t0, double t1, double hz, const std::function<std::optional<float>(double)>& ear) {
    for (double t = t0; t < t1 - 1e-9; t += 1.0 / hz) m.update(t, ear(t));
}

const auto kOpen = [](double) { return std::optional<float>(0.30f); };
const auto kClosed = [](double) { return std::optional<float>(0.10f); };
const auto kNone = [](double) { return std::optional<float>(); };

}  // namespace

int main() {
    {
        EyeStateMachine m;
        feed(m, 0, 2, 30, kOpen);
        check(m.state() == EyeState::OPEN, "open eyes -> OPEN");
        // 150 ms blink: shorter than the 200 ms debounce, must not register.
        feed(m, 2, 2.15, 30, kClosed);
        feed(m, 2.15, 3, 30, kOpen);
        check(m.state() == EyeState::OPEN && m.closed_duration() == 0, "150ms blink filtered by debounce");
    }
    {
        EyeStateMachine m;
        feed(m, 0, 1, 30, kOpen);
        feed(m, 1, 10.5, 30, kClosed);
        check(m.state() == EyeState::CLOSED && !m.alarm(), "9.5s closed -> no alarm yet");
        feed(m, 10.5, 11.5, 30, kClosed);
        check(m.alarm(), "10.5s closed -> alarm");
        check(std::fabs(m.closed_duration() - 10.47) < 0.1, "closed timer counts from closure start (incl. debounce)");
        feed(m, 11.5, 12, 30, kOpen);
        check(m.state() == EyeState::OPEN && !m.alarm(), "eyes open -> alarm cleared");
    }
    {
        // Same scenario at 10 Hz: timing must not depend on the update rate.
        EyeStateMachine m;
        feed(m, 0, 1, 10, kOpen);
        feed(m, 1, 11.2, 10, kClosed);
        check(m.alarm(), "alarm also at 10Hz updates");
    }
    {
        // Hysteresis: EAR hovering between thresholds keeps the current state.
        EyeStateMachine m;
        feed(m, 0, 1, 30, kOpen);
        feed(m, 1, 3, 30, [](double) { return std::optional<float>(0.21f); });
        check(m.state() == EyeState::OPEN, "EAR 0.21 (between thresholds) stays OPEN");
        feed(m, 3, 4, 30, kClosed);
        feed(m, 4, 6, 30, [](double) { return std::optional<float>(0.21f); });
        check(m.state() == EyeState::CLOSED, "EAR 0.21 after closing stays CLOSED");
    }
    {
        // Missing data: a short gap keeps state, a long gap -> UNKNOWN with the timer frozen.
        EyeStateMachine m;
        feed(m, 0, 1, 30, kOpen);
        feed(m, 1, 5, 30, kClosed);
        feed(m, 5, 5.3, 30, kNone);
        check(m.state() == EyeState::CLOSED, "0.3s gap keeps CLOSED");
        feed(m, 5.3, 8, 30, kNone);
        check(m.state() == EyeState::UNKNOWN && !m.alarm(), "long gap -> UNKNOWN, no alarm from missing data");
        const double frozen = m.closed_duration();
        check(frozen > 3.5 && frozen < 4.5, "closed timer frozen during UNKNOWN");
        feed(m, 8, 15, 30, kClosed);
        check(m.alarm(), "closure resumes after gap and reaches alarm");
    }
    {
        // PERCLOS over the window: 30% closed.
        EyeStateMachine m;
        feed(m, 0, 60, 30, [](double t) { return std::optional<float>(std::fmod(t, 10) < 3 ? 0.10f : 0.30f); });
        check(std::fabs(m.perclos() - 0.3) < 0.03, "PERCLOS ~= 30%");
    }
    std::printf("%s\n", failures ? "SOME TESTS FAILED" : "all passed");
    return failures ? 1 : 0;
}
