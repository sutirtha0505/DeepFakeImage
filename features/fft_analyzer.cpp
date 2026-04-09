#include "fft_analyzer.h"

#include "../utils/math_utils.h"

#include <opencv2/imgproc.hpp>

#include <cmath>

namespace deepfake::features {
namespace {

cv::Mat fftShift(const cv::Mat& src) {
    cv::Mat shifted = src.clone();
    const int cx = shifted.cols / 2;
    const int cy = shifted.rows / 2;

    cv::Mat q0(shifted, cv::Rect(0, 0, cx, cy));
    cv::Mat q1(shifted, cv::Rect(cx, 0, shifted.cols - cx, cy));
    cv::Mat q2(shifted, cv::Rect(0, cy, cx, shifted.rows - cy));
    cv::Mat q3(shifted, cv::Rect(cx, cy, shifted.cols - cx, shifted.rows - cy));

    cv::Mat tmp;
    q0.copyTo(tmp);
    q3.copyTo(q0);
    tmp.copyTo(q3);
    q1.copyTo(tmp);
    q2.copyTo(q1);
    tmp.copyTo(q2);
    return shifted;
}

}  // namespace

FeatureResult computeFFT(const cv::Mat& image_bgr) {
    cv::Mat gray;
    cv::cvtColor(image_bgr, gray, cv::COLOR_BGR2GRAY);
    gray.convertTo(gray, CV_32F, 1.0 / 255.0);

    cv::Mat planes[] = {gray, cv::Mat::zeros(gray.size(), CV_32F)};
    cv::Mat complex_frequency;
    cv::merge(planes, 2, complex_frequency);
    cv::dft(complex_frequency, complex_frequency);

    cv::split(complex_frequency, planes);
    cv::Mat magnitude;
    cv::magnitude(planes[0], planes[1], magnitude);
    magnitude += 1.0f;
    cv::log(magnitude, magnitude);
    magnitude = fftShift(magnitude);

    cv::Mat debug_map = utils::math::normalizeMat01(magnitude);

    const cv::Point2f center(magnitude.cols * 0.5f, magnitude.rows * 0.5f);
    const float max_radius = std::sqrt(center.x * center.x + center.y * center.y);
    const float split_radius = max_radius * 0.35f;

    double total_energy = 0.0;
    double high_energy = 0.0;
    for (int y = 0; y < magnitude.rows; ++y) {
        const float* row = magnitude.ptr<float>(y);
        for (int x = 0; x < magnitude.cols; ++x) {
            const float value = row[x];
            const float dx = static_cast<float>(x) - center.x;
            const float dy = static_cast<float>(y) - center.y;
            const float radius = std::sqrt(dx * dx + dy * dy);
            total_energy += value;
            if (radius > split_radius) {
                high_energy += value;
            }
        }
    }

    const float high_ratio =
        static_cast<float>(high_energy / (total_energy + 1e-6));
    const float high_ratio_anomaly = utils::math::clamp01(std::abs(high_ratio - 0.32f) / 0.22f);

    cv::Scalar mean_val;
    cv::Scalar std_val;
    cv::meanStdDev(debug_map, mean_val, std_val);
    const float spectral_spike = utils::math::clamp01(static_cast<float>(std_val[0]) / 0.35f);

    const float score =
        utils::math::clamp01(0.70f * high_ratio_anomaly + 0.30f * spectral_spike);
    return {.name = "fft", .score = score, .debug_map = debug_map};
}

}  // namespace deepfake::features
