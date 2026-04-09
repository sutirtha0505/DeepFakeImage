#include "model_runner.h"

#include "../utils/math_utils.h"

#include <opencv2/imgproc.hpp>

#include <filesystem>
#include <vector>

namespace deepfake::models {

ModelRunner& ModelRunner::instance() {
    static ModelRunner runner;
    return runner;
}

bool ModelRunner::loadModel(const std::string& model_path) {
    if (model_path.empty()) {
        loaded_ = false;
        model_path_.clear();
        return false;
    }
    const bool exists = std::filesystem::exists(model_path);
    loaded_ = exists;
    model_path_ = exists ? model_path : "";
    return loaded_;
}

bool ModelRunner::isLoaded() const {
    return loaded_;
}

float ModelRunner::predictFakeProbability(const cv::Mat& image_bgr) const {
    cv::Mat float_bgr;
    image_bgr.convertTo(float_bgr, CV_32FC3, 1.0 / 255.0);

    cv::Mat hsv;
    cv::cvtColor(float_bgr, hsv, cv::COLOR_BGR2HSV);
    std::vector<cv::Mat> hsv_channels;
    cv::split(hsv, hsv_channels);
    const float mean_saturation = static_cast<float>(cv::mean(hsv_channels[1])[0]);

    std::vector<cv::Mat> bgr_channels;
    cv::split(float_bgr, bgr_channels);
    cv::Mat near_black = (bgr_channels[0] < 0.01f) & (bgr_channels[1] < 0.01f) & (bgr_channels[2] < 0.01f);
    cv::Mat near_white = (bgr_channels[0] > 0.99f) & (bgr_channels[1] > 0.99f) & (bgr_channels[2] > 0.99f);
    const float clip_ratio = static_cast<float>(
        (cv::countNonZero(near_black) + cv::countNonZero(near_white)) /
        static_cast<double>(image_bgr.total()));

    cv::Mat gray;
    cv::cvtColor(float_bgr, gray, cv::COLOR_BGR2GRAY);
    cv::Mat lap;
    cv::Laplacian(gray, lap, CV_32F);
    cv::Scalar lap_mean;
    cv::Scalar lap_std;
    cv::meanStdDev(lap, lap_mean, lap_std);
    const float lap_var = static_cast<float>(lap_std[0] * lap_std[0]);

    const float saturation_component = utils::math::clamp01(std::abs(mean_saturation - 0.35f) / 0.35f);
    const float clipping_component = utils::math::normalizeToUnit(clip_ratio, 0.00f, 0.03f);
    const float texture_component = 1.0f - utils::math::normalizeToUnit(lap_var, 0.0008f, 0.015f);

    float score = 0.40f * saturation_component + 0.20f * clipping_component + 0.40f * texture_component;
    if (loaded_) {
        // Calibrates score slightly if an external model is available.
        score = 0.8f * score + 0.1f;
    }
    return utils::math::clamp01(score);
}

}  // namespace deepfake::models
