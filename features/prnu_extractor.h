#pragma once

#include "feature_result.h"

namespace deepfake::features {

FeatureResult computePRNU(const cv::Mat& image_bgr);

}  // namespace deepfake::features
