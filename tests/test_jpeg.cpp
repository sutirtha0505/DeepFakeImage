#include "../features/jpeg_analyzer.h"
#include "test_common.h"

#include <iostream>

int main() {
    const auto [original, ai] = loadTestImages();
    if (original.empty() || ai.empty()) {
        std::cerr << "Failed to load test images from Images/.\n";
        return 1;
    }

    const auto original_result = deepfake::features::computeJPEG(original);
    const auto ai_result = deepfake::features::computeJPEG(ai);

    if (!validateScore(original_result.score, "JPEG") || !validateScore(ai_result.score, "JPEG")) {
        return 1;
    }
    if (!validateMap(original_result.debug_map, "JPEG") ||
        !validateMap(ai_result.debug_map, "JPEG")) {
        return 1;
    }
    if (!validateDifferent(original_result.score, ai_result.score, "JPEG")) {
        return 1;
    }
    return 0;
}
