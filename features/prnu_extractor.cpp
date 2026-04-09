#include "prnu_extractor.h"

#include "../utils/math_utils.h"

#include <opencv2/imgproc.hpp>

namespace deepfake::features {

FeatureResult computePRNU(const cv::Mat& image_bgr) {
    cv::Mat gray;
    cv::cvtColor(image_bgr, gray, cv::COLOR_BGR2GRAY);
    gray.convertTo(gray, CV_32F, 1.0 / 255.0);

    cv::Mat denoised;
    cv::GaussianBlur(gray, denoised, cv::Size(3, 3), 0.0);

    cv::Mat residual = gray - denoised;
    cv::Mat residual_abs;
    cv::absdiff(residual, cv::Scalar(0.0f), residual_abs);
    cv::Mat debug_map = utils::math::normalizeMat01(residual_abs);

    cv::Scalar residual_mean;
    cv::Scalar residual_std;
    cv::meanStdDev(residual, residual_mean, residual_std);
    const float residual_var = static_cast<float>(residual_std[0] * residual_std[0]);

    cv::Scalar gray_mean;
    cv::Scalar gray_std;
    cv::meanStdDev(gray, gray_mean, gray_std);
    const float gray_var = static_cast<float>(gray_std[0] * gray_std[0]) + 1e-6f;

    const float prnu_ratio = residual_var / gray_var;
    const float ratio_anomaly = utils::math::clamp01(std::abs(prnu_ratio - 0.045f) / 0.05f);

    cv::Mat residual_8u;
    residual_abs.convertTo(residual_8u, CV_8U, 255.0);
    const float entropy = utils::math::shannonEntropy8U(residual_8u);
    const float entropy_anomaly = 1.0f - utils::math::normalizeToUnit(entropy, 4.5f, 7.5f);

    const float score = utils::math::clamp01(0.65f * ratio_anomaly + 0.35f * entropy_anomaly);
    return {.name = "prnu", .score = score, .debug_map = debug_map};
}

}  // namespace deepfake::features
