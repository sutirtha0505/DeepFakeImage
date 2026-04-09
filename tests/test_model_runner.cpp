#include "../models/model_runner.h"
#include "test_common.h"

#include <iostream>

int main() {
    const auto [original, ai] = loadTestImages();
    if (original.empty() || ai.empty()) {
        std::cerr << "Failed to load test images from Images/.\n";
        return 1;
    }

    auto& runner = deepfake::models::ModelRunner::instance();
    runner.loadModel("");

    const float original_score = runner.predictFakeProbability(original);
    const float ai_score = runner.predictFakeProbability(ai);

    if (!validateScore(original_score, "ModelRunner") || !validateScore(ai_score, "ModelRunner")) {
        return 1;
    }
    if (!validateDifferent(original_score, ai_score, "ModelRunner")) {
        return 1;
    }
    return 0;
}
