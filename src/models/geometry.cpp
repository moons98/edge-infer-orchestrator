#include "models/geometry.h"

#include <algorithm>
#include <cmath>

#include <opencv2/imgproc.hpp>

namespace dms {

cv::Matx23f roi_to_crop_affine(const Roi& roi, int dst_w, int dst_h) {
    // crop = S * R(-angle) * (frame - center) + dst_center
    const float c = std::cos(roi.angle), s = std::sin(roi.angle);
    const float sx = dst_w / roi.width, sy = dst_h / roi.height;
    const float a = c * sx, b = s * sx, d = -s * sy, e = c * sy;
    const float tx = dst_w * 0.5f - (a * roi.center.x + b * roi.center.y);
    const float ty = dst_h * 0.5f - (d * roi.center.x + e * roi.center.y);
    return {a, b, tx, d, e, ty};
}

cv::Mat crop_roi(const cv::Mat& frame, const Roi& roi, int dst_w, int dst_h, cv::Matx23f* affine) {
    cv::Matx23f m = roi_to_crop_affine(roi, dst_w, dst_h);
    cv::Mat out;
    cv::warpAffine(frame, out, m, cv::Size(dst_w, dst_h), cv::INTER_LINEAR, cv::BORDER_CONSTANT);
    if (affine) *affine = m;
    return out;
}

cv::Point2f apply_affine(const cv::Matx23f& m, cv::Point2f p) {
    return {m(0, 0) * p.x + m(0, 1) * p.y + m(0, 2), m(1, 0) * p.x + m(1, 1) * p.y + m(1, 2)};
}

cv::Matx23f invert_affine(const cv::Matx23f& m) {
    cv::Matx23f inv;
    cv::invertAffineTransform(m, inv);
    return inv;
}

Roi square_roi_from_points(const std::vector<cv::Point2f>& pts, cv::Point2f p_from, cv::Point2f p_to, float scale) {
    Roi roi;
    roi.angle = std::atan2(p_to.y - p_from.y, p_to.x - p_from.x);
    // Extent of the points in the rotated frame, so the box hugs the face regardless of roll.
    const float c = std::cos(-roi.angle), s = std::sin(-roi.angle);
    float x0 = 1e9f, x1 = -1e9f, y0 = 1e9f, y1 = -1e9f;
    for (const auto& p : pts) {
        float x = c * p.x - s * p.y, y = s * p.x + c * p.y;
        x0 = std::min(x0, x); x1 = std::max(x1, x);
        y0 = std::min(y0, y); y1 = std::max(y1, y);
    }
    const float cx = (x0 + x1) * 0.5f, cy = (y0 + y1) * 0.5f;
    // Back to frame coordinates.
    roi.center = {std::cos(roi.angle) * cx - std::sin(roi.angle) * cy, std::sin(roi.angle) * cx + std::cos(roi.angle) * cy};
    roi.width = roi.height = std::max(x1 - x0, y1 - y0) * scale;
    return roi;
}

}  // namespace dms
