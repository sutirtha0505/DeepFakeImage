#pragma once

#include <vector>

namespace deepfake::fusion {

class DecisionEngine {
public:
    float fuse(const std::vector<float>& feature_scores, float model_score, bool use_model) const;
};

}  // namespace deepfake::fusion
