#include "noise_analyzer.h"

#include "../utils/math_utils.h"

#include <opencv2/imgproc.hpp>

namespace deepfake::features {

FeatureResult computeNoise(const cv::Mat& image_bgr) {
    cv::Mat gray;
    cv::cvtColor(image_bgr, gray, cv::COLOR_BGR2GRAY);
    gray.convertTo(gray, CV_32F, 1.0 / 255.0);

    cv::Mat mean, sq_mean;
    cv::blur(gray, mean, cv::Size(5, 5));
    cv::blur(gray.mul(gray), sq_mean, cv::Size(5, 5));
    cv::Mat local_variance = sq_mean - mean.mul(mean);
    local_variance = cv::max(local_variance, 0);
    cv::Mat debug_map = utils::math::normalizeMat01(local_variance);

    cv::Scalar var_mean;
    cv::Scalar var_std;
    cv::meanStdDev(local_variance, var_mean, var_std);
    const float uniformity_anomaly =
        utils::math::clamp01(1.0f - static_cast<float>(var_std[0]) / 0.02f);

    cv::Mat gray_8u;
    gray.convertTo(gray_8u, CV_8U, 255.0);
    const float entropy = utils::math::shannonEntropy8U(gray_8u);
    const float entropy_anomaly = 1.0f - utils::math::normalizeToUnit(entropy, 5.0f, 7.8f);

    const float score =
        utils::math::clamp01(0.60f * uniformity_anomaly + 0.40f * entropy_anomaly);
    return {.name = "noise", .score = score, .debug_map = debug_map};
}

}  // namespace deepfake::features
