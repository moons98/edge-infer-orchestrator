#pragma once

#include <vector>

#include <opencv2/core.hpp>

namespace dms {

// A rotated rectangle in frame pixels. `angle` (radians) rotates the ROI's x-axis
// from the frame's x-axis, so a face with eyes on a tilted line gets an upright crop.
struct Roi {
    cv::Point2f center;
    float width = 0.f, height = 0.f;
    float angle = 0.f;
};

// Affine that maps the ROI onto a dst_w x dst_h image (frame -> crop).
cv::Matx23f roi_to_crop_affine(const Roi& roi, int dst_w, int dst_h);

// Crop + resize + rotate in one warpAffine. Returns the crop and the frame->crop affine.
cv::Mat crop_roi(const cv::Mat& frame, const Roi& roi, int dst_w, int dst_h, cv::Matx23f* affine = nullptr);

cv::Point2f apply_affine(const cv::Matx23f& m, cv::Point2f p);
cv::Matx23f invert_affine(const cv::Matx23f& m);

// Square ROI around a set of points, aligned with the line p_from -> p_to, scaled by `scale`.
Roi square_roi_from_points(const std::vector<cv::Point2f>& pts, cv::Point2f p_from, cv::Point2f p_to, float scale);

}  // namespace dms
