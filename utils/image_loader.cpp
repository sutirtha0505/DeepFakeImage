#include "image_loader.h"

#include <opencv2/imgcodecs.hpp>

#include <stdexcept>

namespace deepfake::utils {

cv::Mat ImageLoader::loadBGR(const std::string& path) {
    cv::Mat image = cv::imread(path, cv::IMREAD_COLOR);
    if (image.empty()) {
        throw std::runtime_error("Failed to load image: " + path);
    }
    if (image.type() != CV_8UC3) {
        cv::Mat converted;
        image.convertTo(converted, CV_8UC3);
        return converted;
    }
    return image;
}

cv::Mat ImageLoader::toFloat01(const cv::Mat& image_bgr) {
    if (image_bgr.empty()) {
        throw std::runtime_error("Cannot convert empty image to float.");
    }
    cv::Mat float_image;
    image_bgr.convertTo(float_image, CV_32FC3, 1.0 / 255.0);
    return float_image;
}

}  // namespace deepfake::utils
