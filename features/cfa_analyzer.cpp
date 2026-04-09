#include "cfa_analyzer.h"

#include "../utils/math_utils.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <vector>

namespace deepfake::features {

FeatureResult computeCFA(const cv::Mat& image_bgr) {
    cv::Mat float_bgr;
    image_bgr.convertTo(float_bgr, CV_32FC3, 1.0 / 255.0);

    std::vector<cv::Mat> channels;
    cv::split(float_bgr, channels);  // B, G, R
    const cv::Mat& b = channels[0];
    const cv::Mat& g = channels[1];
    const cv::Mat& r = channels[2];

    cv::Mat rb_mean = 0.5f * (r + b);
    cv::Mat cfa_signal = g - rb_mean;
    cv::Mat cfa_abs;
    cv::absdiff(cfa_signal, cv::Scalar(0.0f), cfa_abs);
    cv::Mat debug_map = utils::math::normalizeMat01(cfa_abs);

    double even_sum = 0.0;
    double odd_sum = 0.0;
    int even_count = 0;
    int odd_count = 0;
    for (int y = 0; y < cfa_abs.rows; ++y) {
        const float* row = cfa_abs.ptr<float>(y);
        for (int x = 0; x < cfa_abs.cols; ++x) {
            const bool even = ((x + y) & 1) == 0;
            if (even) {
                even_sum += row[x];
                ++even_count;
            } else {
                odd_sum += row[x];
                ++odd_count;
            }
        }
    }

    const float even_mean = static_cast<float>(even_sum / std::max(1, even_count));
    const float odd_mean = static_cast<float>(odd_sum / std::max(1, odd_count));
    const float parity_contrast =
        std::abs(even_mean - odd_mean) / (even_mean + odd_mean + 1e-6f);

    const float score = 1.0f - utils::math::normalizeToUnit(parity_contrast, 0.02f, 0.15f);
    return {.name = "cfa", .score = utils::math::clamp01(score), .debug_map = debug_map};
}

}  // namespace deepfake::features
