#include "../features/fft_analyzer.h"
#include "test_common.h"

int main() {
    const auto [original, ai] = loadTestImages();

    if (original.empty() || ai.empty()) {
        std::cerr << "Failed to load test images from Images/.\n";
        return 1;
    }

    const auto original_result = deepfake::features::computeFFT(original);
    const auto ai_result = deepfake::features::computeFFT(ai);

    if (!validateScore(original_result.score, "FFT") ||
        !validateScore(ai_result.score, "FFT")) {
        return 1;
    }

    if (!validateMap(original_result.debug_map, "FFT") ||
        !validateMap(ai_result.debug_map, "FFT")) {
        return 1;
    }

    if (!validateDifferent(original_result.score, ai_result.score, "FFT")) {
        return 1;
    }
    return 0;
}
