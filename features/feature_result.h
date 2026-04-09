#pragma once

#include <opencv2/core.hpp>

#include <string>

namespace deepfake::features {

struct FeatureResult {
    std::string name;
    float score = 0.0f;   // Normalized fake probability [0, 1].
    cv::Mat debug_map;    // Optional visualization map.
};

}  // namespace deepfake::features
