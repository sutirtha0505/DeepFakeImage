#pragma once

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <numeric>

namespace deepfake::utils::math {

inline float clamp01(const float value) {
    return std::clamp(value, 0.0f, 1.0f);
}

inline float normalizeToUnit(const float value, const float min_value, const float max_value) {
    const float denom = max_value - min_value;
    if (std::abs(denom) < 1e-6f) {
        return 0.0f;
    }
    return clamp01((value - min_value) / denom);
}

inline cv::Mat normalizeMat01(const cv::Mat& src) {
    cv::Mat dst;
    if (src.empty()) {
        return dst;
    }
    double min_value = 0.0;
    double max_value = 0.0;
    cv::minMaxLoc(src, &min_value, &max_value);
    const double denom = max_value - min_value;
    if (std::abs(denom) < 1e-12) {
        dst = cv::Mat::zeros(src.size(), CV_32F);
        return dst;
    }
    src.convertTo(dst, CV_32F, 1.0 / denom, -min_value / denom);
    return dst;
}

inline float shannonEntropy8U(const cv::Mat& gray8u) {
    CV_Assert(gray8u.type() == CV_8U);
    int histogram[256] = {0};
    for (int y = 0; y < gray8u.rows; ++y) {
        const uchar* row = gray8u.ptr<uchar>(y);
        for (int x = 0; x < gray8u.cols; ++x) {
            ++histogram[row[x]];
        }
    }

    const float total = static_cast<float>(gray8u.total());
    if (total <= 0.0f) {
        return 0.0f;
    }

    float entropy = 0.0f;
    for (const int count : histogram) {
        if (count == 0) {
            continue;
        }
        const float probability = static_cast<float>(count) / total;
        entropy -= probability * std::log2(probability);
    }
    return entropy;
}

inline float meanAbsoluteDifference(const cv::Mat& a, const cv::Mat& b) {
    CV_Assert(!a.empty() && a.size() == b.size() && a.type() == b.type());
    cv::Mat diff;
    cv::absdiff(a, b, diff);
    return static_cast<float>(cv::mean(diff)[0]);
}

}  // namespace deepfake::utils::math
