#include "jpeg_analyzer.h"

#include "../utils/math_utils.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>

namespace deepfake::features {

FeatureResult computeJPEG(const cv::Mat& image_bgr) {
    cv::Mat gray;
    cv::cvtColor(image_bgr, gray, cv::COLOR_BGR2GRAY);
    gray.convertTo(gray, CV_32F, 1.0 / 255.0);

    double boundary_sum = 0.0;
    double intra_sum = 0.0;
    int boundary_count = 0;
    int intra_count = 0;

    cv::Mat debug_map = cv::Mat::zeros(gray.size(), CV_32F);

    for (int y = 1; y < gray.rows; ++y) {
        cv::Mat diff_row;
        cv::absdiff(gray.row(y), gray.row(y - 1), diff_row);
        const float row_diff = static_cast<float>(cv::mean(diff_row)[0]);
        if (y % 8 == 0) {
            boundary_sum += row_diff;
            ++boundary_count;
            debug_map.row(y).setTo(row_diff);
        } else if (y % 8 == 4) {
            intra_sum += row_diff;
            ++intra_count;
        }
    }

    for (int x = 1; x < gray.cols; ++x) {
        cv::Mat diff_col;
        cv::absdiff(gray.col(x), gray.col(x - 1), diff_col);
        const float col_diff = static_cast<float>(cv::mean(diff_col)[0]);
        if (x % 8 == 0) {
            boundary_sum += col_diff;
            ++boundary_count;
            debug_map.col(x).setTo(col_diff);
        } else if (x % 8 == 4) {
            intra_sum += col_diff;
            ++intra_count;
        }
    }

    const float boundary_mean = static_cast<float>(boundary_sum / std::max(1, boundary_count));
    const float intra_mean = static_cast<float>(intra_sum / std::max(1, intra_count));
    const float blockiness =
        (boundary_mean - intra_mean) / (boundary_mean + intra_mean + 1e-6f);
    const float blockiness_anomaly = utils::math::clamp01(std::abs(blockiness - 0.08f) / 0.12f);

    cv::Mat lap;
    cv::Laplacian(gray, lap, CV_32F);
    cv::Scalar lap_mean;
    cv::Scalar lap_std;
    cv::meanStdDev(lap, lap_mean, lap_std);
    const float lap_var = static_cast<float>(lap_std[0] * lap_std[0]);
    const float smoothness_anomaly = 1.0f - utils::math::normalizeToUnit(lap_var, 0.0008f, 0.01f);

    const float score =
        utils::math::clamp01(0.70f * blockiness_anomaly + 0.30f * smoothness_anomaly);
    return {.name = "jpeg", .score = score, .debug_map = utils::math::normalizeMat01(debug_map)};
}

}  // namespace deepfake::features
