#include "core/pipeline.h"

#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <image_path> [model_path]\n";
        return 1;
    }

    const std::string image_path = argv[1];
    const std::string model_path = (argc > 2) ? argv[2] : "";

    try {
        deepfake::core::Pipeline pipeline(model_path);
        const deepfake::core::PipelineOutput output = pipeline.run(image_path);
        std::cout << "Fake Probability: " << output.fake_probability << '\n';
        std::cout << "Label: " << output.label << '\n';
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << '\n';
        return 2;
    }

    return 0;
}
