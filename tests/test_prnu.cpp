#include "../features/prnu_extractor.h"
#include "test_common.h"

int main() {
    const auto [original, ai] = loadTestImages();

    if (original.empty() || ai.empty()) {
        std::cerr << "Failed to load test images from Images/.\n";
        return 1;
    }

    const auto original_result = deepfake::features::computePRNU(original);
    const auto ai_result = deepfake::features::computePRNU(ai);

    if (!validateScore(original_result.score, "PRNU") ||
        !validateScore(ai_result.score, "PRNU")) {
        return 1;
    }

    if (!validateMap(original_result.debug_map, "PRNU") ||
        !validateMap(ai_result.debug_map, "PRNU")) {
        return 1;
    }

    if (!validateDifferent(original_result.score, ai_result.score, "PRNU")) {
        return 1;
    }
    return 0;
}
