#pragma once

#include <opencv2/core.hpp>

#include <string>

namespace deepfake::utils {

class ImageLoader {
public:
    static cv::Mat loadBGR(const std::string& path);
    static cv::Mat toFloat01(const cv::Mat& image_bgr);
};

}  // namespace deepfake::utils
