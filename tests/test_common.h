#pragma once

#include <opencv2/imgcodecs.hpp>

#include <cmath>
#include <iostream>
#include <string>
#include <utility>

inline std::pair<cv::Mat, cv::Mat> loadTestImages() {
    const std::string base = std::string(PROJECT_SOURCE_DIR) + "/Images/";
    const cv::Mat original = cv::imread(base + "original1.jpg", cv::IMREAD_COLOR);
    const cv::Mat ai = cv::imread(base + "ai1.png", cv::IMREAD_COLOR);
    return {original, ai};
}

inline bool validateScore(const float score, const std::string& name) {
    if (score < 0.0f || score > 1.0f) {
        std::cerr << name << " produced out-of-range score: " << score << '\n';
        return false;
    }
    return true;
}

inline bool validateMap(const cv::Mat& map, const std::string& name) {
    if (map.empty()) {
        std::cerr << name << " produced empty debug map.\n";
        return false;
    }
    return true;
}

inline bool validateDifferent(const float a, const float b, const std::string& name) {
    if (std::abs(a - b) < 1e-6f) {
        std::cerr << name << " did not differentiate provided original/AI images.\n";
        return false;
    }
    return true;
}
