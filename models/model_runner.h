#pragma once

#include <opencv2/core.hpp>

#include <string>

namespace deepfake::models {

class ModelRunner {
public:
    static ModelRunner& instance();

    bool loadModel(const std::string& model_path);
    bool isLoaded() const;
    float predictFakeProbability(const cv::Mat& image_bgr) const;

private:
    ModelRunner() = default;

    bool loaded_ = false;
    std::string model_path_;
};

}  // namespace deepfake::models
