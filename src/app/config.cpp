#include "app/config.h"

#include <cstdio>
#include <fstream>
#include <iterator>
#include <set>
#include <sstream>
#include <stdexcept>

#include <opencv2/core/persistence.hpp>

namespace dms {

std::vector<ConfigEntry> config_entries(AppConfig& c) {
    std::vector<ConfigEntry> e;
    auto model = [&](const std::string& name, ModelSpec& m) {
        e.push_back({"models/" + name + "/path", &m.path});
        e.push_back({"models/" + name + "/device", &m.device});
        e.push_back({"models/" + name + "/hz", &m.hz});
    };
    e.push_back({"models/dir", &c.model_dir});
    model("blazeface", c.blazeface);
    e.push_back({"models/landmark/path", &c.landmark.path});
    e.push_back({"models/landmark/device", &c.landmark.device});
    model("blendshape", c.blendshape);
    model("face_attrib", c.face_attrib);

    e.push_back({"camera/manual", &c.camera.manual});
    e.push_back({"camera/exposure", &c.camera.exposure});
    e.push_back({"camera/gain", &c.camera.gain});
    e.push_back({"camera/fixed_white_balance", &c.camera.fixed_white_balance});
    e.push_back({"camera/fixed_focus", &c.camera.fixed_focus});

    e.push_back({"threads/layout", &c.layout});
    e.push_back({"threads/realtime_priority", &c.realtime_priority});
    e.push_back({"threads/cache_dir", &c.cache_dir});

    e.push_back({"tracking/landmark_min_score", &c.landmark_min_score});
    e.push_back({"tracking/mesh_hold_s", &c.mesh_hold_s});
    e.push_back({"tracking/face_max_age_s", &c.face_max_age_s});
    e.push_back({"tracking/attrib_max_age_s", &c.attrib_max_age_s});

    auto& d = c.dms;
    e.push_back({"presence/on_s", &d.presence.on_s});
    e.push_back({"presence/off_s", &d.presence.off_s});

    e.push_back({"eyes/ear_close", &d.eyes.ear_close});
    e.push_back({"eyes/ear_open", &d.eyes.ear_open});
    e.push_back({"eyes/debounce_s", &d.eyes.debounce_s});
    e.push_back({"eyes/grace_s", &d.eyes.grace_s});
    e.push_back({"eyes/alarm_s", &d.eyes.alarm_s});
    e.push_back({"eyes/perclos_window_s", &d.eyes.perclos_window_s});
    e.push_back({"eyes/blink_max_s", &d.eyes.blink_max_s});
    e.push_back({"eyes/microsleep_min_s", &d.eyes.microsleep_min_s});
    e.push_back({"eyes/head_down_deg", &d.head_down_deg});

    e.push_back({"eye_select/near_enter_deg", &c.eye_select.near_enter});
    e.push_back({"eye_select/near_exit_deg", &c.eye_select.near_exit});
    e.push_back({"eye_select/none_enter_deg", &c.eye_select.none_enter});
    e.push_back({"eye_select/none_exit_deg", &c.eye_select.none_exit});
    e.push_back({"eye_select/hold_s", &c.eye_select.hold_s});

    e.push_back({"baseline/calib_s", &d.baseline.calib_s});
    e.push_back({"baseline/max_head_spread_deg", &d.baseline.max_head_spread_deg});
    e.push_back({"baseline/max_gap_s", &d.baseline.max_gap_s});

    e.push_back({"distraction/alarm_s", &d.distraction.alarm_s});
    e.push_back({"distraction/grace_s", &d.distraction.grace_s});
    e.push_back({"distraction/road_yaw_deg", &d.distraction.zone.yaw_deg});
    e.push_back({"distraction/road_pitch_deg", &d.distraction.zone.pitch_deg});
    e.push_back({"distraction/road_yaw_back_deg", &d.distraction.zone.yaw_back_deg});
    e.push_back({"distraction/road_pitch_back_deg", &d.distraction.zone.pitch_back_deg});

    e.push_back({"accessories/on", &d.accessory.on});
    e.push_back({"accessories/off", &d.accessory.off});
    e.push_back({"accessories/hold_s", &d.accessory.hold_s});
    e.push_back({"accessories/max_yaw_deg", &d.attrib_max_yaw_deg});
    e.push_back({"accessories/max_pitch_deg", &d.attrib_max_pitch_deg});

    e.push_back({"alerts/min_on_s", &d.alerts.min_on_s});
    e.push_back({"alerts/clear_s", &d.alerts.clear_s});

    e.push_back({"filters/head/min_cutoff", &c.filter_head.min_cutoff});
    e.push_back({"filters/head/beta", &c.filter_head.beta});
    e.push_back({"filters/gaze/min_cutoff", &c.filter_gaze.min_cutoff});
    e.push_back({"filters/gaze/beta", &c.filter_gaze.beta});
    return e;
}

namespace {

std::vector<std::string> split(const std::string& path) {
    std::vector<std::string> out;
    std::stringstream ss(path);
    for (std::string s; std::getline(ss, s, '/');) out.push_back(s);
    return out;
}

void leaf_paths(const cv::FileNode& n, const std::string& prefix, std::vector<std::string>& out) {
    if (n.isMap()) {
        for (auto it = n.begin(); it != n.end(); ++it)
            leaf_paths(*it, prefix.empty() ? (*it).name() : prefix + "/" + (*it).name(), out);
    } else {
        out.push_back(prefix);
    }
}

void assign(const ConfigEntry& e, const std::string& value) {
    try {
        if (auto p = std::get_if<double*>(&e.ref)) **p = std::stod(value);
        else if (auto p = std::get_if<float*>(&e.ref)) **p = std::stof(value);
        else if (auto p = std::get_if<int*>(&e.ref)) **p = std::stoi(value);
        else **std::get_if<std::string*>(&e.ref) = value;
    } catch (const std::logic_error&) {
        throw std::invalid_argument("bad value for " + e.path + ": " + value);
    }
}

}  // namespace

std::vector<std::string> load_config(const std::string& path, AppConfig& c) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot read config " + path);
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    // OpenCV's YAML reader insists on its "%YAML:1.0" header; hand-written files often lack it.
    if (text.rfind("%YAML", 0) != 0) text = "%YAML:1.0\n---\n" + text;
    cv::FileStorage fs(text, cv::FileStorage::READ | cv::FileStorage::MEMORY | cv::FileStorage::FORMAT_YAML);
    if (!fs.isOpened()) throw std::runtime_error("cannot parse config " + path);
    const auto entries = config_entries(c);
    std::set<std::string> known;
    for (const auto& e : entries) {
        known.insert(e.path);
        cv::FileNode n = fs.root();
        for (const auto& part : split(e.path)) {
            n = n[part];
            if (n.empty()) break;
        }
        if (n.empty()) continue;
        if (auto p = std::get_if<double*>(&e.ref)) **p = static_cast<double>(n);
        else if (auto p = std::get_if<float*>(&e.ref)) **p = static_cast<float>(n);
        else if (auto p = std::get_if<int*>(&e.ref)) **p = static_cast<int>(n);
        else **std::get_if<std::string*>(&e.ref) = static_cast<std::string>(n);
    }
    std::vector<std::string> in_file, unknown;
    leaf_paths(fs.root(), "", in_file);
    for (const auto& p : in_file)
        if (!known.count(p)) unknown.push_back(path + ": unknown key " + p);
    return unknown;
}

void set_config_value(AppConfig& c, const std::string& assignment) {
    const auto eq = assignment.find('=');
    if (eq == std::string::npos) throw std::invalid_argument("--set needs path=value, got " + assignment);
    const std::string key = assignment.substr(0, eq), value = assignment.substr(eq + 1);
    for (const auto& e : config_entries(c))
        if (e.path == key) return assign(e, value);
    throw std::invalid_argument("--set: unknown key " + key);
}

std::string dump_config(AppConfig c) {
    std::ostringstream o;
    o << "%YAML:1.0\n---\n";
    std::vector<std::string> prev;
    char num[64];
    for (const auto& e : config_entries(c)) {
        const auto parts = split(e.path);
        size_t same = 0;  // open the sections this key does not share with the previous one
        while (same + 1 < parts.size() && same < prev.size() && prev[same] == parts[same]) ++same;
        for (size_t i = same; i + 1 < parts.size(); ++i) o << std::string(2 * i, ' ') << parts[i] << ":\n";
        o << std::string(2 * (parts.size() - 1), ' ') << parts.back() << ": ";
        if (auto p = std::get_if<double*>(&e.ref)) std::snprintf(num, sizeof(num), "%g", **p), o << num;
        else if (auto p = std::get_if<float*>(&e.ref)) std::snprintf(num, sizeof(num), "%g", static_cast<double>(**p)), o << num;
        else if (auto p = std::get_if<int*>(&e.ref)) o << **p;
        else o << '"' << **std::get_if<std::string*>(&e.ref) << '"';
        o << "\n";
        prev = parts;
    }
    return o.str();
}

}  // namespace dms
