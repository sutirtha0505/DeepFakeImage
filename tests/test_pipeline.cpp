#include "../core/pipeline.h"

#include <iostream>
#include <string>

int main() {
    deepfake::core::Pipeline pipeline("");

    const std::string base = std::string(PROJECT_SOURCE_DIR) + "/Images/";
    const auto original_output = pipeline.run(base + "original1.jpg");
    const auto ai_output = pipeline.run(base + "ai1.png");

    if (original_output.feature_results.size() != 5 || ai_output.feature_results.size() != 5) {
        std::cerr << "Pipeline did not return all feature results.\n";
        return 1;
    }

    if (original_output.fake_probability < 0.0f || original_output.fake_probability > 1.0f ||
        ai_output.fake_probability < 0.0f || ai_output.fake_probability > 1.0f) {
        std::cerr << "Pipeline produced out-of-range fake probability.\n";
        return 1;
    }

    if (original_output.label.empty() || ai_output.label.empty()) {
        std::cerr << "Pipeline produced empty label.\n";
        return 1;
    }
    return 0;
}
