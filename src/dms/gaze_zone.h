#pragma once

#include <deque>
#include <optional>
#include <vector>

namespace dms {

// Angles in degrees, yaw + = image right. Pitch + = up for a gaze (camera frame, as FusedGaze) but
// + = down for the head pose (PnP); both are only judged against their own baseline.
struct Angles {
    float yaw = 0, pitch = 0;
};

// The driver's own "looking at the road" direction, taken while they settle in. The camera
// sits below and to the side of the face, so straight ahead is not (0, 0) (head pitch reads
// about -23 deg on the test videos).
// It is taken from the last calib_s seconds in which the head held still: the 90th percentile
// distance from the median head pose stays within max_head_spread_deg. When the head moves, the
// oldest samples are dropped until that holds again, so calibration finishes calib_s after the
// driver settles (not after a fixed window that happened to start mid-turn). The baselines are
// the medians of head pose and of gaze. Gaze itself is not used to decide stillness: eyeLook
// jitters by 10-30 deg even when looking ahead, and the median takes care of it.
// No head pose for max_gap_s (face lost) starts over; eyes closed only leave out gaze samples.
// gaze2 (optional) is a second gaze estimate with its own baseline (fused gaze, gaze_select.h).
struct BaselineConfig {
    double calib_s = 3.0;
    float max_head_spread_deg = 5.0f;
    double max_gap_s = 0.5;
};

class Baseline {
public:
    // Why the last attempt started over (shown to the driver).
    enum class Restart { NONE, MOVED, LOST };

    explicit Baseline(BaselineConfig cfg = {}) : cfg_(cfg) {}
    // head: none = no face. gaze: none when it is not to be trusted (eyes closed).
    void update(double t, std::optional<Angles> head, std::optional<Angles> gaze,
                std::optional<Angles> gaze2 = std::nullopt);
    bool ready() const { return ready_; }
    double progress(double t) const;  // 0..1 while calibrating
    Angles head() const { return head_; }
    Angles gaze() const { return gaze_; }
    bool has_gaze2() const { return has_gaze2_; }  // there were gaze2 samples to take it from
    Angles gaze2() const { return gaze2_; }
    double ready_t() const { return ready_t_; }  // when it calibrated
    Restart last_restart() const { return restart_; }
    double last_restart_t() const { return restart_t_; }
    const BaselineConfig& config() const { return cfg_; }
    void reset();

private:
    struct Sample {
        double t;
        Angles head;
        std::optional<Angles> gaze, gaze2;
    };

    BaselineConfig cfg_;
    bool ready_ = false;
    double last_sample_t_ = -1, ready_t_ = -1;
    Restart restart_ = Restart::NONE;
    double restart_t_ = -1;
    std::deque<Sample> win_;  // the still stretch so far
    Angles head_, gaze_, gaze2_;
    bool has_gaze2_ = false;
};
const char* to_string(Baseline::Restart r);

// Where the gaze is relative to the baseline. ROAD within +-yaw_deg / +-pitch_deg; once outside,
// it has to come back within the smaller *_back_deg box (hysteresis at the edge). LEFT / RIGHT are
// the driver's: yaw + (image right, the camera faces the driver) is the driver's LEFT.
enum class Zone { UNKNOWN, ROAD, LEFT, RIGHT, UP, DOWN, AWAY };
const char* to_string(Zone z);

struct ZoneConfig {
    float yaw_deg = 20, pitch_deg = 15;
    float yaw_back_deg = 16, pitch_back_deg = 12;
};

Zone classify(Angles rel, bool was_on_road, const ZoneConfig& cfg);

// Long distraction (Euro NCAP 3-4 s), in the same steps as the eyes:
//   per-frame zone (hysteresis at the edge) -> debounced zone (a new zone must hold zone_hold_s)
//   -> off-road time accumulated on the debounced zone -> alarm at alarm_s.
// The debounce absorbs one-frame gaze jitter, so the alarm comes zone_hold_s + alarm_s after the
// gaze leaves (0.2 + 3.0 s, inside Euro NCAP's 3-4 s). The timer resets once the debounced zone
// has been back on the road for back_hold_s; a shorter stay only pauses it. Eyes closed: zone and
// timer hold (that is drowsiness, not distraction). No gaze for longer than grace_s while the
// driver is present (head turned far away, face lost): AWAY.
struct DistractionConfig {
    double alarm_s = 3.0;
    double grace_s = 0.5;
    double back_hold_s = 0.3;
    double zone_hold_s = 0.2;  // debounce: the zone (zone(): timer, screen, CSV) changes after holding this long
    ZoneConfig zone;
};

class DistractionMonitor {
public:
    explicit DistractionMonitor(DistractionConfig cfg = {}) : cfg_(cfg) {}
    // rel: gaze minus baseline, or nullopt when there is no gaze.
    void update(double t, std::optional<Angles> rel, bool eyes_closed);
    Zone zone() const { return shown_; }
    Zone raw_zone() const { return zone_; }
    double off_road_s() const { return off_s_; }
    bool alarm() const { return off_s_ >= cfg_.alarm_s - 1e-6; }
    const DistractionConfig& config() const { return cfg_; }
    void reset();

private:
    DistractionConfig cfg_;
    Zone zone_ = Zone::UNKNOWN;
    double off_s_ = 0;
    double last_t_ = -1, last_gaze_t_ = -1e9;
    double road_since_ = -1;  // start of the current stretch on the road (-1: off the road)
    Zone shown_ = Zone::UNKNOWN, shown_cand_ = Zone::UNKNOWN;
    double shown_cand_since_ = -1;
};

}  // namespace dms
