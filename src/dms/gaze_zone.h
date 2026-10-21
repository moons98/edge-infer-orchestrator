#pragma once

#include <optional>
#include <vector>

namespace dms {

// Angles in degrees: yaw + = image right, pitch + = up (camera frame, as FusedGaze).
struct Angles {
    float yaw = 0, pitch = 0;
};

// The driver's own "looking at the road" direction, taken while they settle in. The camera
// sits below and to the side of the face, so straight ahead is not (0, 0) (head pitch reads
// about -23 deg on the test videos).
// Over calib_s of open-eyed samples the head must hold still (90th percentile distance from the
// median <= max_head_spread_deg, else start over); the baselines are the medians of head pose
// and of gaze. Gaze itself is not used to decide stillness: eyeLook jitters by 10-30 deg even
// when looking ahead, and the median takes care of it.
struct BaselineConfig {
    double calib_s = 3.0;
    float max_head_spread_deg = 5.0f;
};

class Baseline {
public:
    explicit Baseline(BaselineConfig cfg = {}) : cfg_(cfg) {}
    // Samples with no head or gaze (no face, eyes closed) are skipped.
    void update(double t, std::optional<Angles> head, std::optional<Angles> gaze);
    bool ready() const { return ready_; }
    double progress(double t) const;  // 0..1 while calibrating
    Angles head() const { return head_; }
    Angles gaze() const { return gaze_; }
    void reset();

private:
    BaselineConfig cfg_;
    bool ready_ = false;
    double start_ = -1;
    std::vector<Angles> heads_, gazes_;
    Angles head_, gaze_;
};

// Where the gaze is relative to the baseline. ROAD within +-yaw_deg / +-pitch_deg; once outside,
// it has to come back within the smaller *_back_deg box (hysteresis at the edge).
enum class Zone { UNKNOWN, ROAD, LEFT, RIGHT, UP, DOWN, AWAY };
const char* to_string(Zone z);

struct ZoneConfig {
    float yaw_deg = 20, pitch_deg = 15;
    float yaw_back_deg = 16, pitch_back_deg = 12;
};

Zone classify(Angles rel, bool was_on_road, const ZoneConfig& cfg);

// Long distraction (Euro NCAP 3-4 s): off-road time accumulates while the gaze is outside the
// road zone and resets when it is back on the road. Eyes closed: the timer holds (that is
// drowsiness, not distraction). No gaze for longer than grace_s while the driver is present
// (head turned far away, face lost): counts as AWAY.
struct DistractionConfig {
    double alarm_s = 3.5;
    double grace_s = 0.5;
    ZoneConfig zone;
};

class DistractionMonitor {
public:
    explicit DistractionMonitor(DistractionConfig cfg = {}) : cfg_(cfg) {}
    // rel: gaze minus baseline, or nullopt when there is no gaze.
    void update(double t, std::optional<Angles> rel, bool eyes_closed);
    Zone zone() const { return zone_; }
    double off_road_s() const { return off_s_; }
    bool alarm() const { return off_s_ >= cfg_.alarm_s - 1e-6; }
    const DistractionConfig& config() const { return cfg_; }
    void reset();

private:
    DistractionConfig cfg_;
    Zone zone_ = Zone::UNKNOWN;
    double off_s_ = 0;
    double last_t_ = -1, last_gaze_t_ = -1e9;
};

}  // namespace dms
