// DMS judgement logic on synthetic signals. Run: ./build/test_dms
#include <cmath>
#include <cstdio>
#include <functional>
#include <optional>
#include <vector>

#include "dms/accessories.h"
#include "dms/alerts.h"
#include "dms/display_gaze.h"
#include "dms/dms_monitor.h"
#include "dms/eye_select.h"
#include "dms/gate.h"
#include "dms/gaze_select.h"
#include "dms/one_euro.h"
#include "dms/gaze_zone.h"
#include "dms/presence.h"
#include "dms/recent_median.h"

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
        // Gaze jitters (eyeLook) while the head holds still: still calibrates, gaze = median.
        long k = 0;
        run(0, 3.1, 30, [&](double t) { b.update(t, Angles{2.f, -23.f}, Angles{(k++ % 3) * 10.f - 10.f, 4.f}); });
        check(b.ready() && std::abs(b.head().pitch + 23) < 0.01f && std::abs(b.gaze().yaw) < 0.01f,
              "baseline: still head, jittery gaze -> medians");
        Baseline c;
        run(0, 3.1, 30, [&](double t) { c.update(t, Angles{t < 2 ? 0.f : 30.f, -23.f}, Angles{0, 0}); });
        check(!c.ready(), "baseline: head turning during calibration restarts it");
        run(3.1, 6.3, 30, [&](double t) { c.update(t, Angles{2.f, -23.f}, Angles{1.f, 3.f}); });
        check(c.ready() && std::abs(c.gaze().pitch - 3) < 0.01f, "baseline: calibrates on the next steady 3s");

        // A big move starts over at once, not after the 3 s window.
        Baseline m;
        run(0, 1.5, 30, [&](double t) { m.update(t, Angles{t < 1 ? 0.f : 20.f, -23.f}, Angles{0, 0}); });
        check(m.last_restart() == Baseline::Restart::MOVED && m.last_restart_t() < 1.2 && m.progress(1.49) < 0.2,
              "baseline: 20 deg head move restarts within a few frames");
        run(1.5, 4.1, 30, [&](double t) { m.update(t, Angles{20.f, -23.f}, Angles{0, 0}); });
        check(m.ready() && std::abs(m.ready_t() - 4.0) < 0.04 && std::abs(m.head().yaw - 20) < 0.01f,
              "baseline: ready 3 s after the restart");

        // Face lost for longer than max_gap_s: start over; a blink-length gap does not.
        Baseline g;
        run(0, 3.1, 30, [&](double t) {
            if (t < 1.0 || t >= 1.3) g.update(t, Angles{0, -23.f}, Angles{0, 0});
        });
        check(g.ready() && g.last_restart() == Baseline::Restart::NONE, "baseline: 0.3 s gap (blink) keeps going");
        Baseline l;
        run(0, 3.1, 30, [&](double t) {
            if (t < 1.0 || t >= 1.8) l.update(t, Angles{0, -23.f}, Angles{0, 0});
        });
        check(!l.ready() && l.last_restart() == Baseline::Restart::LOST, "baseline: 0.8 s without a face starts over");
        run(3.1, 4.9, 30, [&](double t) { l.update(t, Angles{0, -23.f}, Angles{0, 0}); });
        check(l.ready() && std::abs(l.ready_t() - 4.8) < 0.04, "baseline: ready 3 s after the face came back");
        Baseline e;
        run(0, 3.1, 30, [&](double t) {
            const bool closed = t >= 1.0 && t < 2.0;
            e.update(t, Angles{0, -23.f}, closed ? std::nullopt : std::optional<Angles>(Angles{0, 4.f}));
        });
        check(e.ready() && e.last_restart() == Baseline::Restart::NONE && std::abs(e.gaze().pitch - 4) < 0.01f,
              "baseline: eyes closed 1 s (head still seen) keeps going");
        Baseline z;
        run(0, 3.1, 30, [&](double t) { z.update(t, Angles{0, -23.f}, t < 1.0 ? std::optional<Angles>(Angles{0, 4.f}) : std::nullopt); });
        check(!z.ready(), "baseline: mostly eyes closed -> not enough gaze, keeps collecting");
        // Settling slowly after a turn: ready 3 s after the head is still, not after a window
        // that started mid-turn and is thrown away whole.
        Baseline s2;
        run(0, 6, 30, [&](double t) { s2.update(t, Angles{t < 1 ? -40.f + 40.f * static_cast<float>(t) : 0.f, -23.f}, Angles{0, 0}); });
        check(s2.ready() && s2.ready_t() < 4.3, "baseline: ready ~3 s after settling from a slow turn");
        l.reset();
        check(!l.ready() && l.last_restart() == Baseline::Restart::NONE, "baseline: reset clears it");
    }
    {
        ZoneConfig z;
        check(classify({10, 5}, true, z) == Zone::ROAD, "zone: (10, 5) on road");
        check(classify({-25, 0}, true, z) == Zone::RIGHT, "zone: yaw -25 (image left) -> driver's RIGHT");
        check(classify({0, -20}, true, z) == Zone::DOWN, "zone: pitch -20 -> DOWN");
        check(classify({18, 0}, false, z) == Zone::LEFT, "zone: coming back, 18 deg is still outside");
        check(classify({18, 0}, true, z) == Zone::ROAD, "zone: on road, 18 deg is inside (hysteresis)");
    }
    {
        DistractionMonitor m;
        run(0, 1, 30, [&](double t) { m.update(t, Angles{0, 0}, false); });
        run(1, 4.1, 30, [&](double t) { m.update(t, Angles{30, 0}, false); });
        check(m.zone() == Zone::LEFT && !m.alarm(), "distraction: 3.1s off road (2.9s debounced) -> no alarm yet");
        run(4.1, 4.3, 30, [&](double t) { m.update(t, Angles{30, 0}, false); });
        check(m.alarm(), "distraction: 0.2s debounce + 3.0s off road -> alarm");
        run(4.3, 5, 30, [&](double t) { m.update(t, Angles{0, 0}, false); });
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
        check(!m.alarm() && std::abs(m.off_road_s() - 0.8) < 0.05, "distraction: timer holds while eyes are closed");
        DistractionMonitor n;
        run(0, 1, 30, [&](double t) { n.update(t, Angles{0, 0}, false); });
        run(1, 1.4, 30, [&](double t) { n.update(t, std::nullopt, false); });
        check(n.zone() == Zone::ROAD, "distraction: 0.4s without gaze keeps the zone");
        run(1.4, 5.1, 30, [&](double t) { n.update(t, std::nullopt, false); });
        check(n.zone() == Zone::AWAY && n.alarm(), "distraction: face lost while present -> AWAY, alarm");
    }
    {
        // One stray on-road frame in a real distraction never reaches the debounced zone: the timer keeps counting.
        DistractionMonitor m;
        run(0, 1, 30, [&](double t) { m.update(t, Angles{0, 0}, false); });
        run(1, 3, 30, [&](double t) { m.update(t, Angles{30, 0}, false); });
        m.update(3.0, Angles{0, 0}, false);
        check(m.raw_zone() == Zone::ROAD && m.zone() == Zone::LEFT && m.off_road_s() > 1.7, "distraction: one on-road frame keeps the off-road time");
        run(3.0 + 1 / 30.0, 4.7, 30, [&](double t) { m.update(t, Angles{30, 0}, false); });
        check(m.alarm(), "distraction: ... and the alarm still comes 3.2s after leaving the road");
        // A real look back (>= back_hold_s) resets it.
        DistractionMonitor n;
        run(0, 1, 30, [&](double t) { n.update(t, Angles{0, 0}, false); });
        run(1, 3, 30, [&](double t) { n.update(t, Angles{30, 0}, false); });
        run(3, 3.4, 30, [&](double t) { n.update(t, Angles{0, 0}, false); });
        check(n.off_road_s() > 1.7, "distraction: 0.4s back on the road (0.2s debounced) only pauses the timer");
        run(3.4, 3.6, 30, [&](double t) { n.update(t, Angles{0, 0}, false); });
        check(n.off_road_s() == 0, "distraction: 0.6s back on the road (debounce + 0.3s hold) resets the timer");
        run(3.6, 5.6, 30, [&](double t) { n.update(t, Angles{30, 0}, false); });
        check(!n.alarm(), "distraction: 2s + 2s with a real look back in between -> no alarm");
    }
    {
        // Plausibility gate: a fast but smooth turn passes, a single jump does not.
        MotionGate<1> g;
        bool all_ok = true;
        run(0, 1, 30, [&](double t) { all_ok &= g.update(t, {static_cast<float>(300 * t)}, {15}); });  // 300 deg/s
        check(all_ok, "gate: a 300 deg/s smooth turn passes");
        MotionGate<1> h;
        run(0, 1, 30, [&](double t) { h.update(t, {0}, {15}); });
        check(!h.update(1.0, {30}, {15}), "gate: a 30 deg jump in one frame is rejected");
        check(h.update(1.0 + 1 / 30.0, {0}, {15}), "gate: ... and the track goes on from before the jump");
        // A real step (the jump stays): accepted on the third frame, then followed.
        MotionGate<1> k;
        run(0, 1, 30, [&](double t) { k.update(t, {0}, {15}); });
        const bool r1 = k.update(1.0, {40}, {15}), r2 = k.update(1.0 + 1 / 30.0, {40}, {15}),
                   r3 = k.update(1.0 + 2 / 30.0, {40}, {15}), r4 = k.update(1.0 + 3 / 30.0, {40}, {15});
        check(!r1 && !r2 && r3 && r4 && k.restarts() == 1, "gate: a jump that stays is accepted after accept_after frames");
        // Nothing accepted for longer than max_gap_s: no prediction, accept.
        MotionGate<1> m;
        m.update(0, {0}, {15});
        m.update(1 / 30.0, {0}, {15});
        check(m.update(0.6, {50}, {15}), "gate: after a gap any value is accepted");
    }
    {
        // Gaze selection on baseline-relative gazes: adas while they agree, blendshape while not.
        GazeSelector g;
        run(0, 1, 30, [&](double t) { g.update(t, Angles{2, 0}, Angles{0, 0}); });
        check(g.used() == GazeSelector::Source::ADAS, "gaze select: agree -> adas");
        run(1, 1.1, 30, [&](double t) { g.update(t, Angles{45, 0}, Angles{0, 20}); });
        check(g.used() == GazeSelector::Source::ADAS, "gaze select: 0.1s of disagreement keeps adas");
        std::optional<Angles> out;
        run(1.1, 1.5, 30, [&](double t) { out = g.update(t, Angles{45, 0}, Angles{0, 20}); });
        check(g.used() == GazeSelector::Source::BLENDSHAPE && out && out->pitch == 20, "gaze select: lasting disagreement -> blendshape");
        run(1.5, 2, 30, [&](double t) { g.update(t, Angles{2, 0}, Angles{0, 0}); });
        check(g.used() == GazeSelector::Source::ADAS && g.switches() == 2, "gaze select: agreeing again -> back to adas");
        g.update(2.0, std::nullopt, Angles{0, 0});
        check(g.used() == GazeSelector::Source::BLENDSHAPE, "gaze select: adas missing on a frame -> blendshape");
    }
    {
        // Each gaze gets its own baseline, so their offset does not count as disagreement.
        DmsConfig c;
        c.fuse_gaze = true;
        DmsMonitor m(c);
        auto at = [](double t, Angles adas, Angles bs) {
            DmsInput in;
            in.t = t, in.face = true, in.ear = 0.3f, in.head = Angles{0, -20}, in.gaze = adas, in.gaze_alt = bs;
            return in;
        };
        run(0, 8, 30, [&](double t) { m.update(at(t, {10, 5}, {0, 0})); });
        check(m.baseline().ready() && m.baseline().has_gaze2(), "fused: both gaze baselines taken");
        check(m.gaze_used() == GazeSelector::Source::ADAS && m.gaze_rel() && std::abs(m.gaze_rel()->yaw) < 0.5,
              "fused: on the road, adas relative to its own baseline");
        run(8, 9, 30, [&](double t) { m.update(at(t, {55, 30}, {0, 30})); });  // looking up: adas yaw goes off
        check(m.gaze_used() == GazeSelector::Source::BLENDSHAPE && m.distraction().zone() == Zone::UP,
              "fused: adas yaw wrong when looking up -> blendshape, zone UP");
    }
    {
        // Display gaze: carried over a short gap in the direction it was moving, then gone.
        DisplayGaze d;
        run(0, 1, 30, [&](double t) { d.update(t, Angles{static_cast<float>(30 * t), 0}, 0, 0, false); });  // 30 deg/s
        const auto a = d.update(1.0 + 0.1, std::nullopt, 0, 0, false);
        check(a && a->strength < 1 && a->gaze.yaw > 29 && a->gaze.yaw < 33, "display gaze: a gap is carried over, moving on and fading");
        check(!d.update(1.0 + 0.4, std::nullopt, 0, 0, false), "display gaze: gone after hold_s");
        d.update(2.0, Angles{0, 0}, 0, 0, false);
        check(!d.update(2.0 + 1 / 30.0, Angles{0, 0}, 0, 0, true), "display gaze: hidden at once with the eyes closed");
    }
    {
        // EAR median of 3: a one-frame spike goes, a 2-frame blink stays (one frame later).
        RecentMedian m;
        std::vector<float> in = {0.3f, 0.3f, 0.1f, 0.3f, 0.3f, 0.1f, 0.1f, 0.3f, 0.3f, 0.3f}, out;
        for (size_t i = 0; i < in.size(); ++i) out.push_back(*m.update(i / 30.0, in[i]));
        check(out[2] == 0.3f && out[3] == 0.3f, "ear median: a one-frame dip is dropped");
        check(out[6] == 0.1f && out[7] == 0.1f && out[8] == 0.3f, "ear median: a two-frame blink stays two frames");
        check(!m.update(1.0, std::nullopt), "ear median: a missing value stays missing");
    }
    {
        // Accessories: averaged probability, so one stray result does not even start the hold.
        AccessoryMonitor a;
        run(0, 3, 30, [&](double t) { a.update(t, AccessoryProbs{0.95f, 0, 0}); });
        check(a.worn(AccessoryMonitor::GLASSES), "accessories: glasses on");
        a.update(3.0, AccessoryProbs{0.0f, 0, 0});
        check(a.probability(AccessoryMonitor::GLASSES) > 0.9f, "accessories: one 0.0 result barely moves the average");
    }
    {
        // Debounced zone: a 0.1 s visit elsewhere does not change it (nor the timer).
        DistractionMonitor m;
        run(0, 1, 30, [&](double t) { m.update(t, Angles{0, 0}, false); });
        run(1, 1.1, 30, [&](double t) { m.update(t, Angles{0, -30}, false); });
        check(m.zone() == Zone::ROAD && m.raw_zone() == Zone::DOWN && m.off_road_s() == 0, "zone: a 0.1s dip is debounced away");
        run(1.1, 1.5, 30, [&](double t) { m.update(t, Angles{0, -30}, false); });
        check(m.zone() == Zone::DOWN, "zone: shown after holding 0.2s");
    }
    {
        // 10 Hz updates give the same timing.
        DistractionMonitor m;
        run(0, 1, 10, [&](double t) { m.update(t, Angles{0, 0}, false); });
        run(1, 4.6, 10, [&](double t) { m.update(t, Angles{-30, 0}, false); });
        check(m.alarm(), "distraction: alarm at 10 Hz too");
    }
    {
        AlertManager a;
        auto ev = a.update(0, true, false, true);
        check(ev.size() == 1 && a.shown() == Alert::DISTRACTED, "alerts: distraction raised");
        a.update(0.3, true, false, false);
        a.update(0.9, true, false, false);
        check(a.active(Alert::DISTRACTED), "alerts: stays at least 1s");
        a.update(1.0, true, false, false);
        check(!a.active(Alert::DISTRACTED), "alerts: cleared after 1s and 0.5s without the condition");
        a.update(2.0, true, true, true);
        check(a.shown() == Alert::DROWSY, "alerts: drowsy outranks distraction");
        // Flicker: condition toggles every 0.1s -> must stay on.
        bool always_on = true;
        for (int i = 0; i < 30; ++i) {
            a.update(2.1 + i * 0.1, true, i % 2 == 0, false);
            always_on &= a.active(Alert::DROWSY);
        }
        check(always_on, "alerts: flickering condition does not toggle the alert");
        a.update(5.5, true, true, true);  // both on
        ev = a.update(6, false, true, true);
        check(!a.active(Alert::DROWSY) && !a.active(Alert::DISTRACTED) && ev.size() == 2, "alerts: absent clears all");
    }
    {
        // End to end: 3s to PRESENT, 3s calibration, then 4s looking away -> distraction.
        DmsMonitor m;
        auto in = [](double t, float ear, Angles g) {
            DmsInput i;
            i.t = t;
            i.face = true;
            i.ear = ear;
            i.gaze = g;
            i.head = Angles{0, -23};
            i.attrib = AccessoryProbs{};
            return i;
        };
        run(0, 3.1, 30, [&](double t) { m.update(in(t, 0.3f, {0, 20})); });
        check(m.present() && !m.baseline().ready(), "monitor: present, calibrating");
        run(3.1, 6.3, 30, [&](double t) { m.update(in(t, 0.3f, {0, 20})); });
        check(m.baseline().ready(), "monitor: calibrated");
        run(6.3, 10.0, 30, [&](double t) { m.update(in(t, 0.3f, {35, 20})); });
        check(m.alerts().shown() == Alert::DISTRACTED, "monitor: looking right 3.7s -> DISTRACTED");
        run(10.0, 11.5, 30, [&](double t) { m.update(in(t, 0.3f, {0, 20})); });
        run(11.5, 14.7, 30, [&](double t) { m.update(in(t, 0.1f, {0, 20})); });
        check(m.alerts().shown() == Alert::DROWSY && !m.show_gaze(), "monitor: eyes closed 3.2s -> DROWSY, gaze hidden");
        // Head down (pitch +35 from baseline) with low EAR: looking down, not asleep.
        DmsMonitor h;
        run(0, 6.5, 30, [&](double t) { h.update(in(t, 0.3f, {0, 20})); });
        run(6.5, 11, 30, [&](double t) {
            DmsInput i = in(t, 0.11f, {0, -30});
            i.head = Angles{0, 12};
            h.update(i);
        });
        check(h.eye_note() == DmsMonitor::EyeNote::HEAD_DOWN && h.alerts().shown() == Alert::DISTRACTED,
              "monitor: head down + low EAR -> looking down -> DISTRACTED, not DROWSY");
        // Eyes close a frame before the head-down is seen: the leftover CLOSED must not pause the
        // distraction timer (it did for the eye state's 0.5 s grace).
        DmsMonitor k;
        run(0, 6.5, 30, [&](double t) { k.update(in(t, 0.3f, {0, 20})); });
        run(6.5, 6.8, 30, [&](double t) { k.update(in(t, 0.11f, {0, -30})); });  // closing, head still level
        double alarm_t = -1;
        run(6.8, 11, 30, [&](double t) {
            DmsInput i = in(t, 0.11f, {0, -30});
            i.head = Angles{0, 12};
            k.update(i);
            if (alarm_t < 0 && k.alerts().shown() == Alert::DISTRACTED) alarm_t = t;
        });
        // Off road from 6.5; held only while the eyes read CLOSED before the head-down is seen
        // (6.7-6.8): 6.5 + 0.2 debounce + 3.0 + 0.1.
        check(alarm_t > 0 && alarm_t <= 6.5 + 0.2 + 3.0 + 0.1 + 1e-6, "monitor: head down right after closing -> distraction on time");
        DmsMonitor s;
        auto sun = [&](double t, float ear) {
            DmsInput i = in(t, ear, {0, 20});
            i.attrib = AccessoryProbs{0.1f, 0.95f, 0.0f};
            return i;
        };
        run(0, 8, 30, [&](double t) { s.update(sun(t, 0.3f)); });
        run(8, 13, 30, [&](double t) { s.update(sun(t, 0.1f)); });
        check(s.eye_note() == DmsMonitor::EyeNote::SUNGLASSES && s.alerts().shown() == Alert::NONE,
              "monitor: sunglasses -> eyes not judged, no drowsiness alarm");
        run(13, 17, 30, [&](double t) {
            DmsInput i;
            i.t = t;
            s.update(i);
        });
        check(!s.present() && s.alerts().shown() == Alert::NONE, "monitor: driver leaves -> ABSENT, no alerts");
        check(s.baseline().ready(), "monitor: baseline kept while absent");
        s.recalibrate();
        check(!s.baseline().ready(), "monitor: recalibrate starts the baseline over");
        // Recalibrating while DISTRACTED: the off-road time belonged to the old baseline, so the
        // alert clears (after its 0.5 s) instead of holding until the new baseline is ready.
        DmsMonitor rc;
        run(0, 6.5, 30, [&](double t) { rc.update(in(t, 0.3f, {0, 20})); });
        run(6.5, 10.5, 30, [&](double t) { rc.update(in(t, 0.3f, {35, 20})); });
        check(rc.alerts().shown() == Alert::DISTRACTED, "monitor: looking right -> DISTRACTED before recalibrating");
        rc.recalibrate();
        run(10.5, 11.2, 30, [&](double t) { rc.update(in(t, 0.3f, {35, 20})); });
        check(!rc.baseline().ready() && rc.distraction().off_road_s() == 0 && rc.alerts().shown() == Alert::NONE,
              "monitor: recalibrate clears the distraction timer and its alert");

        // Sunglasses: drowsiness is not judged, distraction still is.
        DmsMonitor sd;
        run(0, 8, 30, [&](double t) { sd.update(sun(t, 0.3f)); });
        run(8, 12, 30, [&](double t) {
            DmsInput i = sun(t, 0.3f);
            i.gaze = Angles{35, 20};
            sd.update(i);
        });
        check(sd.eye_note() == DmsMonitor::EyeNote::SUNGLASSES && sd.alerts().shown() == Alert::DISTRACTED,
              "monitor: sunglasses + looking right -> DISTRACTED");

        // Head down with low EAR (not judged), then head back up with the eyes still closed:
        // drowsiness counts from when the eyes can be judged again.
        DmsMonitor hb;
        run(0, 6.5, 30, [&](double t) { hb.update(in(t, 0.3f, {0, 20})); });
        run(6.5, 8.5, 30, [&](double t) {
            DmsInput i = in(t, 0.11f, {0, -30});
            i.head = Angles{0, 12};
            hb.update(i);
        });
        double drowsy_t = -1;
        run(8.5, 13, 30, [&](double t) {
            hb.update(in(t, 0.11f, {0, 20}));
            if (drowsy_t < 0 && hb.alerts().shown() == Alert::DROWSY) drowsy_t = t;
        });
        check(drowsy_t >= 8.5 + 3.0 - 1e-6 && drowsy_t < 8.5 + 3.0 + 0.1,
              "monitor: head back up, eyes still closed -> DROWSY 3 s after the eyes are judged again");

        // face_attrib on a face turned away is not trusted: the icons hold.
        DmsMonitor at;
        run(0, 6.5, 30, [&](double t) { at.update(in(t, 0.3f, {0, 20})); });
        run(6.5, 9, 30, [&](double t) {
            DmsInput i = in(t, 0.3f, {40, 20});
            i.head = Angles{40, -23};
            i.attrib = AccessoryProbs{0.1f, 0.98f, 0.0f};
            at.update(i);
        });
        check(!at.accessories().worn(AccessoryMonitor::SUNGLASSES), "monitor: sunglasses reported on a turned face -> ignored");
        run(9, 11, 30, [&](double t) {
            DmsInput i = in(t, 0.3f, {0, 20});
            i.attrib = AccessoryProbs{0.1f, 0.98f, 0.0f};
            at.update(i);
        });
        check(at.accessories().worn(AccessoryMonitor::SUNGLASSES), "monitor: same result on a frontal face -> worn");
    }
    {
        // The same scenario at 10, 15 and 30 Hz: alerts come on at the same times (within one
        // update period), so the judgement does not depend on the camera or model rate.
        auto scenario = [](double hz) {
            DmsMonitor m;
            std::vector<std::pair<Alert, double>> on;
            run(0, 22, hz, [&](double t) {
                DmsInput i;
                i.t = t;
                i.face = true;
                i.head = Angles{0, -23};
                i.attrib = AccessoryProbs{};
                const bool away = t >= 7 && t < 11.5, closed = t >= 13 && t < 17.5;
                i.ear = closed ? 0.1f : 0.3f;
                i.gaze = away ? Angles{35, 20} : Angles{0, 20};
                for (const auto& e : m.update(i))
                    if (e.on) on.push_back({e.alert, e.t});
            });
            return on;
        };
        const auto ref = scenario(30);
        bool same = ref.size() == 2 && ref[0].first == Alert::DISTRACTED && ref[1].first == Alert::DROWSY;
        for (double hz : {10.0, 15.0}) {
            const auto r = scenario(hz);
            same &= r.size() == ref.size();
            for (size_t k = 0; same && k < r.size(); ++k)
                same &= r[k].first == ref[k].first && std::abs(r[k].second - ref[k].second) <= 1.0 / hz + 1e-6;
        }
        std::printf("      30 Hz: DISTRACTED %.2f s, DROWSY %.2f s\n", ref.size() > 0 ? ref[0].second : -1,
                    ref.size() > 1 ? ref[1].second : -1);
        check(same, "monitor: 10 / 15 / 30 Hz give the same alerts within one period");
        check(ref.size() == 2 && std::abs(ref[0].second - (7 + 0.2 + 3.0)) < 1e-6, "monitor: DISTRACTED 0.2 s debounce + 3.0 s after looking away");
    }
    {
        // Slow head turn 0 -> 55 -> 0 deg: each boundary crossed exactly once each way.
        EyeSelector sel;
        std::vector<EyeUse> seq;
        double t = 0;
        auto feed = [&](float yaw) {
            const EyeUse u = sel.update(t += 1.0 / 30, yaw);
            if (seq.empty() || seq.back() != u) seq.push_back(u);
        };
        for (int i = 0; i <= 550; ++i) feed(i * 0.1f);
        for (int i = 550; i >= 0; --i) feed(i * 0.1f);
        check(seq == std::vector<EyeUse>({EyeUse::BOTH, EyeUse::IMG_LEFT, EyeUse::NONE, EyeUse::IMG_LEFT, EyeUse::BOTH}),
              "eye select: slow turn right and back changes once per boundary");
        seq.clear();
        sel.reset();
        for (int i = 0; i <= 550; ++i) feed(-i * 0.1f);
        check(seq.size() == 3 && seq[1] == EyeUse::IMG_RIGHT, "eye select: turning left uses the image-right eye");
        // Jitter around both boundaries (+-3 deg) never flips.
        EyeSelector j;
        int flips = 0;
        double tj = 0;
        for (int i = 0; i < 10; ++i) j.update(tj += 1.0 / 30, 30);  // into near-eye
        EyeUse last = j.value();
        for (int i = 0; i < 300; ++i) {
            const EyeUse u = j.update(tj += 1.0 / 30, i % 2 ? 22.f : 28.f);
            flips += u != last;
            last = u;
        }
        for (int i = 0; i < 300; ++i) {
            const EyeUse u = j.update(tj += 1.0 / 30, i % 2 ? 39.f : 45.f);
            flips += u != last;
            last = u;
        }
        check(flips <= 1, "eye select: jitter at 25 and 42 deg flips at most once");
        // A single-frame yaw spike (44 -> 34 -> 44, as PnP does near 45 deg) does not flip.
        EyeSelector k;
        double tk = 0;
        for (int i = 0; i < 30; ++i) k.update(tk += 1.0 / 30, 45);
        const EyeUse before = k.value();
        k.update(tk += 1.0 / 30, 34);
        const EyeUse during = k.update(tk += 1.0 / 30, 44);
        check(before == EyeUse::NONE && during == EyeUse::NONE, "eye select: one-frame yaw spike ignored (hold 0.15s)");
    }
    {
        // Still + noise: strongly smoothed. Step: follows within a few frames. Gap: restarts.
        OneEuro f({0.5, 0.03});
        double sq_raw = 0, sq_f = 0, prev_raw = 0, prev_f = 0;
        for (int i = 0; i < 300; ++i) {
            const double x = (i % 2 ? 0.5 : -0.5), y = f(i / 30.0, x);
            if (i > 30) {
                sq_raw += (x - prev_raw) * (x - prev_raw);
                sq_f += (y - prev_f) * (y - prev_f);
            }
            prev_raw = x;
            prev_f = y;
        }
        check(sq_f < 0.1 * sq_raw, "one euro: frame jitter reduced > 90% when still");
        OneEuro g({0.5, 0.03});
        double y = 0;
        for (int i = 0; i < 30; ++i) y = g(i / 30.0, 0);
        for (int i = 30; i < 36; ++i) y = g(i / 30.0, 40);  // 40 deg head turn, 0.2 s later
        check(y > 30, "one euro: follows a 40 deg step within 0.2 s");
        y = g(2.0, -10);
        check(y == -10, "one euro: restarts after a gap");
    }
    std::printf(failures ? "%d failed\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}
