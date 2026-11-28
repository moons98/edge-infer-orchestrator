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
        feed(m, 1, 3.9, 30, kClosed);
        check(m.state() == EyeState::CLOSED && !m.alarm(), "2.9s closed -> no alarm yet");
        feed(m, 3.9, 4.1, 30, kClosed);
        check(m.alarm(), "3.1s closed -> alarm");
        check(std::fabs(m.closed_duration() - 2.87) < 0.1, "closed timer counts from the debounced closure (0.2 s after closing)");
        feed(m, 4.1, 5, 30, kOpen);
        check(m.state() == EyeState::OPEN && !m.alarm(), "eyes open -> alarm cleared");
    }
    {
        // Same scenario at 10 Hz: timing must not depend on the update rate.
        EyeStateMachine m;
        feed(m, 0, 1, 10, kOpen);
        feed(m, 1, 4.2, 10, kClosed);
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
        feed(m, 1, 2.5, 30, kClosed);
        feed(m, 2.5, 2.8, 30, kNone);
        check(m.state() == EyeState::CLOSED, "0.3s gap keeps CLOSED");
        feed(m, 2.8, 5, 30, kNone);
        check(m.state() == EyeState::UNKNOWN && !m.alarm(), "long gap -> UNKNOWN, no alarm from missing data");
        const double frozen = m.closed_duration();
        check(frozen > 1.5 && frozen < 2.5, "closed timer frozen during UNKNOWN");
        feed(m, 5, 7, 30, kClosed);
        check(m.alarm(), "closure resumes after gap and reaches alarm");
    }
    {
        // PERCLOS over the window: 30% closed.
        EyeStateMachine m;
        feed(m, 0, 60, 30, [](double t) { return std::optional<float>(std::fmod(t, 10) < 3 ? 0.10f : 0.30f); });
        check(std::fabs(m.perclos() - 0.3) < 0.03, "PERCLOS ~= 30%");
    }
    {
        // EAR 0.19 = eyes looking down with the camera below the face: must stay OPEN.
        EyeStateMachine m;
        feed(m, 0, 1, 30, kOpen);
        feed(m, 1, 6, 30, [](double) { return std::optional<float>(0.19f); });
        check(m.state() == EyeState::OPEN && !m.alarm(), "EAR 0.19 (looking down) stays OPEN");
    }
    {
        // Blinks are below the debounce, so they are measured before it: count and length.
        EyeStateMachine m;
        feed(m, 0, 1, 30, kOpen);
        for (int i = 0; i < 5; ++i) {
            const double t0 = 1 + i * 2.0;
            feed(m, t0, t0 + 0.2, 30, kClosed);
            feed(m, t0 + 0.2, t0 + 2.0, 30, kOpen);
        }
        check(m.blinks() == 5, "5 blinks of 200ms counted");
        check(std::fabs(m.mean_blink_s() - 0.2) < 0.04, "mean blink ~= 200ms");
        check(m.state() == EyeState::OPEN, "blinks never reach CLOSED");
        feed(m, 11, 12.5, 30, kClosed);
        feed(m, 12.5, 13, 30, kOpen);
        check(m.microsleeps() == 1 && !m.alarm(), "1.5s closure = microsleep, no alarm");
        check(m.blinks() == 5, "microsleep is not a blink");
    }
    {
        // Relative blink counting (blink_close_ratio): shallow quick blinks that never reach the
        // closed threshold count; looking down (EAR drops and stays) and a long closure do not.
        EyeStateConfig c;
        c.blink_close_ratio = 0.75f;
        EyeStateMachine m(c);
        auto both = [&](double t0, double t1, float e) {
            for (double t = t0; t < t1 - 1e-9; t += 1.0 / 30) {
                m.update(t, e);
                m.update_blink(t, e);
            }
        };
        both(0, 2, 0.30f);
        for (int i = 0; i < 3; ++i) {
            const double t0 = 2 + i * 1.5;
            both(t0, t0 + 0.1, 0.19f);  // 3 frames at 63% of the open level, above ear_close
            both(t0 + 0.1, t0 + 1.5, 0.30f);
        }
        check(m.blinks() == 3, "3 shallow 100ms blinks counted (relative)");
        check(m.state() == EyeState::OPEN, "shallow blinks leave the eyes OPEN");
        both(6.5, 7.5, 0.30f);
        m.update_blink(7.5, 0.10f);  // one-frame dip: still a blink before the median
        both(7.5 + 1.0 / 30, 9, 0.30f);
        check(m.blinks() == 4, "one-frame dip counted");
        both(9, 11.5, 0.19f);  // looking down: EAR drops and stays
        both(11.5, 13, 0.30f);
        check(m.blinks() == 4, "looking down is not a blink");
        both(13, 14.5, 0.10f);  // 1.5 s closure
        both(14.5, 16, 0.30f);
        check(m.blinks() == 4 && m.microsleeps() == 1, "long closure: microsleep, not a blink");
        both(16, 20, 0.11f);  // eyes kept closed (drowsy): the level must not follow them down
        for (int i = 0; i < 3; ++i) {
            m.update(20 + i * 0.5, 0.05f), m.update_blink(20 + i * 0.5, 0.05f);
            both(20 + i * 0.5 + 1.0 / 30, 20.5 + i * 0.5, 0.11f);
        }
        check(m.blinks() == 4, "wobbles with the eyes closed are not blinks");
    }
    std::printf("%s\n", failures ? "SOME TESTS FAILED" : "all passed");
    return failures ? 1 : 0;
}
