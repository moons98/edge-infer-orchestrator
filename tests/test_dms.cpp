// DMS judgement logic on synthetic signals. Run: ./build/test_dms
#include <cmath>
#include <cstdio>
#include <functional>
#include <optional>

#include "dms/accessories.h"
#include "dms/gaze_zone.h"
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
    {
        Baseline b;
        run(0, 3.1, 30, [&](double t) { b.update(t, Angles{5.f + (t > 1.5f ? 1.f : 0.f), 23.f}); });
        check(b.ready() && std::abs(b.value().yaw - 6) < 1.01f && std::abs(b.value().pitch - 23) < 0.01f,
              "baseline: median of 3s looking ahead");
        Baseline c;
        run(0, 3.1, 30, [&](double t) { c.update(t, Angles{t < 2 ? 0.f : 30.f, 20.f}); });
        check(!c.ready(), "baseline: a glance away during calibration restarts it");
        run(3.1, 6.3, 30, [&](double t) { c.update(t, Angles{2.f, 20.f}); });
        check(c.ready() && std::abs(c.value().yaw - 2) < 0.01f, "baseline: calibrates on the next steady 3s");
    }
    {
        ZoneConfig z;
        check(classify({10, 5}, true, z) == Zone::ROAD, "zone: (10, 5) on road");
        check(classify({-25, 0}, true, z) == Zone::LEFT, "zone: yaw -25 -> LEFT");
        check(classify({0, -20}, true, z) == Zone::DOWN, "zone: pitch -20 -> DOWN");
        check(classify({18, 0}, false, z) == Zone::RIGHT, "zone: coming back, 18 deg is still outside");
        check(classify({18, 0}, true, z) == Zone::ROAD, "zone: on road, 18 deg is inside (hysteresis)");
    }
    {
        DistractionMonitor m;
        run(0, 1, 30, [&](double t) { m.update(t, Angles{0, 0}, false); });
        run(1, 4.4, 30, [&](double t) { m.update(t, Angles{30, 0}, false); });
        check(m.zone() == Zone::RIGHT && !m.alarm(), "distraction: 3.4s off road -> no alarm yet");
        run(4.4, 4.6, 30, [&](double t) { m.update(t, Angles{30, 0}, false); });
        check(m.alarm(), "distraction: 3.5s off road -> alarm");
        run(4.6, 5, 30, [&](double t) { m.update(t, Angles{0, 0}, false); });
        check(!m.alarm() && m.off_road_s() == 0, "distraction: back on road -> cleared");
    }
    {
        // Boundary jitter 17..22 deg: with hysteresis it must not reset the timer every frame.
        DistractionMonitor m;
        run(0, 1, 30, [&](double t) { m.update(t, Angles{0, 0}, false); });
        long i = 0;
        run(1, 5, 30, [&](double t) { m.update(t, Angles{(i++ % 2) ? 17.f : 22.f, 0}, false); });
        check(m.alarm(), "distraction: jitter across the edge still accumulates (hysteresis)");
    }
    {
        DistractionMonitor m;
        run(0, 1, 30, [&](double t) { m.update(t, Angles{0, -25}, false); });
        run(1, 5, 30, [&](double t) { m.update(t, Angles{0, -25}, true); });
        check(!m.alarm() && std::abs(m.off_road_s() - 1.0) < 0.05, "distraction: timer holds while eyes are closed");
        DistractionMonitor n;
        run(0, 1, 30, [&](double t) { n.update(t, Angles{0, 0}, false); });
        run(1, 1.4, 30, [&](double t) { n.update(t, std::nullopt, false); });
        check(n.zone() == Zone::ROAD, "distraction: 0.4s without gaze keeps the zone");
        run(1.4, 5.1, 30, [&](double t) { n.update(t, std::nullopt, false); });
        check(n.zone() == Zone::AWAY && n.alarm(), "distraction: face lost while present -> AWAY, alarm");
    }
    {
        // 10 Hz updates give the same timing.
        DistractionMonitor m;
        run(0, 1, 10, [&](double t) { m.update(t, Angles{0, 0}, false); });
        run(1, 4.6, 10, [&](double t) { m.update(t, Angles{-30, 0}, false); });
        check(m.alarm(), "distraction: alarm at 10 Hz too");
    }
    std::printf(failures ? "%d failed\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}
