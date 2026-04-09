#include "../features/cfa_analyzer.h"
#include "test_common.h"

#include <iostream>

int main() {
    const auto [original, ai] = loadTestImages();
    if (original.empty() || ai.empty()) {
        std::cerr << "Failed to load test images from Images/.\n";
        return 1;
    }

    const auto original_result = deepfake::features::computeCFA(original);
    const auto ai_result = deepfake::features::computeCFA(ai);

    if (!validateScore(original_result.score, "CFA") || !validateScore(ai_result.score, "CFA")) {
        return 1;
    }
    if (!validateMap(original_result.debug_map, "CFA") ||
        !validateMap(ai_result.debug_map, "CFA")) {
        return 1;
    }
    if (original_result.debug_map.size() != original.size() ||
        ai_result.debug_map.size() != ai.size()) {
        std::cerr << "CFA debug map shape mismatch.\n";
        return 1;
    }
    return 0;
}
