#pragma once

#include "../features/feature_result.h"

#include <string>
#include <vector>

namespace deepfake::core {

struct PipelineOutput {
    float fake_probability = 0.0f;
    std::string label;
    float model_score = 0.0f;
    std::vector<features::FeatureResult> feature_results;
};

class Pipeline {
public:
    explicit Pipeline(std::string model_path = "");
    PipelineOutput run(const std::string& image_path) const;

private:
    std::string model_path_;
};

}  // namespace deepfake::core
