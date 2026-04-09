#include "../fusion/decision_engine.h"

#include <cmath>
#include <iostream>
#include <vector>

int main() {
    deepfake::fusion::DecisionEngine engine;

    const std::vector<float> feature_scores = {0.2f, 0.3f, 0.4f, 0.5f, 0.6f};
    const float fused_without_model = engine.fuse(feature_scores, 0.9f, false);
    const float fused_with_model = engine.fuse(feature_scores, 0.9f, true);

    if (fused_without_model < 0.0f || fused_without_model > 1.0f ||
        fused_with_model < 0.0f || fused_with_model > 1.0f) {
        std::cerr << "Decision engine produced out-of-range output.\n";
        return 1;
    }

    if (fused_with_model <= fused_without_model) {
        std::cerr << "Decision engine did not increase score with high model input.\n";
        return 1;
    }

    const float fused_high = engine.fuse({1.0f, 1.0f, 1.0f, 1.0f, 1.0f}, 1.0f, true);
    const float fused_low = engine.fuse({0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, 0.0f, true);
    if (!(fused_high > fused_low) || std::abs(fused_high - fused_low) < 0.5f) {
        std::cerr << "Decision engine lacks dynamic range between extreme inputs.\n";
        return 1;
    }
    return 0;
}
