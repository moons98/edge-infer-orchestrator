// DMS judgement logic on synthetic signals. Run: ./build/test_dms
#include <cmath>
#include <cstdio>
#include <functional>
#include <optional>

#include "dms/accessories.h"
#include "dms/presence.h"

using namespace dms;

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++failures;
}

// Call f(t) at `hz` from t0 to t1 (t1 excluded).
void run(double t0, double t1, double hz, const std::function<void(double)>& f) {
    const long n = std::lround((t1 - t0) * hz);
    for (long i = 0; i < n; ++i) f(t0 + i / hz);
}

}  // namespace

int main() {
    {
        DelayedBool d(1.0, 0.5);
        run(0, 0.9, 30, [&](double t) { d.update(t, true); });
        check(!d.value(), "DelayedBool: 0.9s of true < on_s keeps false");
        run(0.9, 1.1, 30, [&](double t) { d.update(t, true); });
        check(d.value(), "DelayedBool: >= on_s of true -> true");
        run(1.1, 1.5, 30, [&](double t) { d.update(t, false); });
        run(1.5, 1.6, 30, [&](double t) { d.update(t, std::nullopt); });
        run(1.6, 1.9, 30, [&](double t) { d.update(t, false); });
        check(d.value(), "DelayedBool: missing input restarts the wait");
    }
    {
        PresenceMonitor p;
        run(0, 2.9, 30, [&](double t) { p.update(t, true); });
        run(2.9, 4, 30, [&](double t) { p.update(t, false); });
        check(!p.present(), "presence: 2.9s seen then gone -> stays ABSENT");
        run(4, 7.1, 30, [&](double t) { p.update(t, true); });
        check(p.present(), "presence: 3s seen -> PRESENT");
        run(7.1, 9.1, 30, [&](double t) { p.update(t, false); });
        run(9.1, 10, 30, [&](double t) { p.update(t, true); });
        check(p.present(), "presence: 2s gap while PRESENT -> stays PRESENT");
        run(10, 13.1, 30, [&](double t) { p.update(t, false); });
        check(!p.present(), "presence: 3s missing -> ABSENT");
    }
    {
        // Same at 7 Hz: thresholds are in seconds, not frames.
        PresenceMonitor p;
        run(0, 3.2, 7, [&](double t) { p.update(t, true); });
        check(p.present(), "presence: 3s seen at 7 Hz -> PRESENT");
    }
    {
        // The app feeds the latest (2 Hz) face_attrib result at display rate; same here at 10 Hz.
        AccessoryMonitor a;
        AccessoryProbs on{0.9f, 0.05f, 0.0f}, mid{0.55f, 0.05f, 0.0f}, off{0.1f, 0.05f, 0.0f};
        run(0, 0.9, 10, [&](double t) { a.update(t, on); });
        check(!a.worn(AccessoryMonitor::GLASSES), "glasses: 0.9s detected -> not yet");
        run(0.9, 1.1, 10, [&](double t) { a.update(t, on); });
        check(a.worn(AccessoryMonitor::GLASSES), "glasses: >= 1s detected -> worn");
        run(1.1, 4, 10, [&](double t) { a.update(t, mid); });
        check(a.worn(AccessoryMonitor::GLASSES), "glasses: 0.55 (between thresholds) keeps worn");
        run(4, 4.5, 10, [&](double t) { a.update(t, off); });  // one low face_attrib result
        run(4.5, 5, 10, [&](double t) { a.update(t, on); });
        check(a.worn(AccessoryMonitor::GLASSES), "glasses: one low result (0.5s) does not remove the icon");
        run(5, 6.1, 10, [&](double t) { a.update(t, off); });
        check(!a.worn(AccessoryMonitor::GLASSES), "glasses: low for >= 1s -> not worn");
        check(!a.worn(AccessoryMonitor::SUNGLASSES) && !a.worn(AccessoryMonitor::MASK), "others stay off");
        run(6.1, 8, 10, [&](double t) { a.update(t, std::nullopt); });
        check(!a.worn(AccessoryMonitor::GLASSES), "no face: states hold");
    }
    std::printf(failures ? "%d failed\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}
