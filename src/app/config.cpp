#include "app/config.h"

#include <cstdio>
#include <fstream>
#include <iterator>
#include <map>
#include <sstream>
#include <stdexcept>

#include <opencv2/core/persistence.hpp>

namespace dms {

std::vector<ConfigEntry> config_entries(AppConfig& c) {
    std::vector<ConfigEntry> e;
    std::string file;  // the file the entries below belong to
    auto add = [&](const std::string& path, ConfigRef ref) { e.push_back({file, path, ref}); };

    file = "camera";
    add("camera/manual", &c.camera.manual);
    add("camera/exposure", &c.camera.exposure);
    add("camera/gain", &c.camera.gain);
    add("camera/fixed_white_balance", &c.camera.fixed_white_balance);
    add("camera/fixed_focus", &c.camera.fixed_focus);
    add("display/mirror", &c.display_mirror);

    file = "models";
    auto model = [&](const std::string& name, ModelSpec& m) {
        add("models/" + name + "/path", &m.path);
        add("models/" + name + "/device", &m.device);
        add("models/" + name + "/hz", &m.hz);
    };
    add("models/dir", &c.model_dir);
    model("blazeface", c.blazeface);
    add("models/landmark/path", &c.landmark.path);
    add("models/landmark/device", &c.landmark.device);
    // Set by what the landmark model outputs (an int8 model reads closed eyes higher and never
    // reports presence below 0.5), so they change together with the model.
    add("models/landmark/min_score", &c.landmark_min_score);
    add("models/landmark/ear_close", &c.dms.eyes.ear_close);
    add("models/landmark/ear_open", &c.dms.eyes.ear_open);
    model("blendshape", c.blendshape);
    model("face_attrib", c.face_attrib);
    model("adas_gaze", c.adas_gaze);
    add("models/gaze_source", &c.gaze_source);

    file = "runtime";
    add("threads/layout", &c.layout);
    add("threads/realtime_priority", &c.realtime_priority);
    add("threads/cache_dir", &c.cache_dir);
    add("tracking/mesh_hold_s", &c.mesh_hold_s);
    add("tracking/reseed_dist", &c.reseed_dist);
    add("tracking/reseed_scale_lo", &c.reseed_scale_lo);
    add("tracking/reseed_scale_hi", &c.reseed_scale_hi);
    add("tracking/assoc_max_age_s", &c.assoc_max_age_s);
    add("tracking/attrib_max_age_s", &c.attrib_max_age_s);
    add("filters/head/min_cutoff", &c.filter_head.min_cutoff);
    add("filters/head/beta", &c.filter_head.beta);
    add("filters/gaze/min_cutoff", &c.filter_gaze.min_cutoff);
    add("filters/gaze/beta", &c.filter_gaze.beta);
    add("gating/on", &c.gate_on);
    add("gating/face_shift", &c.gate_face_shift);
    add("gating/face_scale", &c.gate_face_scale);
    add("gating/head_deg", &c.gate_head_deg);
    add("gating/gaze_deg", &c.gate_gaze_deg);
    add("gating/accept_after", &c.gate_accept_after);
    add("gating/max_gap_s", &c.gate_max_gap_s);
    add("gating/ear_asym", &c.gate_ear_asym);
    add("filters/ear_median_n", &c.ear_median_n);
    add("gaze_fusion/max_diff_deg", &c.dms.gaze_select.max_diff_deg);
    add("gaze_fusion/hold_s", &c.dms.gaze_select.hold_s);

    file = "dms";
    auto& d = c.dms;
    add("presence/on_s", &d.presence.on_s);
    add("presence/off_s", &d.presence.off_s);

    add("eyes/debounce_s", &d.eyes.debounce_s);
    add("eyes/grace_s", &d.eyes.grace_s);
    add("eyes/alarm_s", &d.eyes.alarm_s);
    add("eyes/perclos_window_s", &d.eyes.perclos_window_s);
    add("eyes/blink_max_s", &d.eyes.blink_max_s);
    add("eyes/microsleep_min_s", &d.eyes.microsleep_min_s);
    add("eyes/blink_close_ratio", &d.eyes.blink_close_ratio);
    add("eyes/blink_open_ratio", &d.eyes.blink_open_ratio);
    add("eyes/blink_level_s", &d.eyes.blink_level_s);
    add("eyes/head_down_deg", &d.head_down_deg);

    add("eye_select/near_enter_deg", &c.eye_select.near_enter);
    add("eye_select/near_exit_deg", &c.eye_select.near_exit);
    add("eye_select/none_enter_deg", &c.eye_select.none_enter);
    add("eye_select/none_exit_deg", &c.eye_select.none_exit);
    add("eye_select/hold_s", &c.eye_select.hold_s);

    add("baseline/calib_s", &d.baseline.calib_s);
    add("baseline/max_head_spread_deg", &d.baseline.max_head_spread_deg);
    add("baseline/max_gap_s", &d.baseline.max_gap_s);

    add("distraction/alarm_s", &d.distraction.alarm_s);
    add("distraction/grace_s", &d.distraction.grace_s);
    add("distraction/back_hold_s", &d.distraction.back_hold_s);
    add("distraction/zone_hold_s", &d.distraction.zone_hold_s);
    add("distraction/road_yaw_deg", &d.distraction.zone.yaw_deg);
    add("distraction/road_pitch_deg", &d.distraction.zone.pitch_deg);
    add("distraction/road_yaw_back_deg", &d.distraction.zone.yaw_back_deg);
    add("distraction/road_pitch_back_deg", &d.distraction.zone.pitch_back_deg);

    add("accessories/on", &d.accessory.on);
    add("accessories/off", &d.accessory.off);
    add("accessories/hold_s", &d.accessory.hold_s);
    add("accessories/smooth_s", &d.accessory.smooth_s);
    add("accessories/max_yaw_deg", &d.attrib_max_yaw_deg);
    add("accessories/max_pitch_deg", &d.attrib_max_pitch_deg);

    add("alerts/min_on_s", &d.alerts.min_on_s);
    add("alerts/clear_s", &d.alerts.clear_s);
    return e;
}

const std::vector<std::string>& config_files() {
    static const std::vector<std::string> files = {"camera", "models", "runtime", "dms"};
    return files;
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

std::vector<std::string> load_config(const std::string& path, const std::string& file, AppConfig& c) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot read config " + path);
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    // OpenCV's YAML reader insists on its "%YAML:1.0" header; hand-written files often lack it.
    if (text.rfind("%YAML", 0) != 0) text = "%YAML:1.0\n---\n" + text;
    cv::FileStorage fs(text, cv::FileStorage::READ | cv::FileStorage::MEMORY | cv::FileStorage::FORMAT_YAML);
    if (!fs.isOpened()) throw std::runtime_error("cannot parse config " + path);
    const auto entries = config_entries(c);
    std::map<std::string, std::string> owner;  // key -> the file it belongs to
    for (const auto& e : entries) owner[e.path] = e.file;
    std::vector<std::string> in_file, unknown;
    leaf_paths(fs.root(), "", in_file);
    for (const auto& p : in_file) {
        const auto it = owner.find(p);
        if (it == owner.end()) unknown.push_back(path + ": unknown key " + p);
        // One place per key: a value that could come from two files is a value nobody can find.
        else if (it->second != file)
            throw std::invalid_argument(path + ": " + p + " belongs in " + it->second + ".yaml, not " + file + ".yaml");
    }
    for (const auto& e : entries) {
        if (e.file != file) continue;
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

std::string dump_config(AppConfig c, const std::string& file) {
    std::ostringstream o;
    o << "%YAML:1.0\n---\n";
    std::vector<std::string> prev;
    std::string prev_file;
    char num[64];
    for (const auto& e : config_entries(c)) {
        if (!file.empty() && e.file != file) continue;
        if (file.empty() && e.file != prev_file) o << "# ---- " << e.file << ".yaml\n";
        prev_file = e.file;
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
