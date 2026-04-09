#include "decision_engine.h"

#include "../core/config.h"
#include "../utils/math_utils.h"

#include <array>

namespace deepfake::fusion {

float DecisionEngine::fuse(const std::vector<float>& feature_scores,
                           const float model_score,
                           const bool use_model) const {
    static constexpr std::array<float, 5> kFeatureWeights = {
        core::config::kWeightFFT,
        core::config::kWeightPRNU,
        core::config::kWeightCFA,
        core::config::kWeightNoise,
        core::config::kWeightJPEG,
    };

    double weighted_sum = 0.0;
    double total_weight = 0.0;
    for (size_t i = 0; i < feature_scores.size() && i < kFeatureWeights.size(); ++i) {
        const float weight = kFeatureWeights[i];
        weighted_sum += weight * utils::math::clamp01(feature_scores[i]);
        total_weight += weight;
    }

    if (use_model) {
        weighted_sum += core::config::kWeightModel * utils::math::clamp01(model_score);
        total_weight += core::config::kWeightModel;
    }

    if (total_weight <= 1e-6) {
        return 0.5f;
    }
    return utils::math::clamp01(static_cast<float>(weighted_sum / total_weight));
}

}  // namespace deepfake::fusion
