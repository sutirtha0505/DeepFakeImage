#include "../utils/image_loader.h"

#include <iostream>
#include <string>

int main() {
    const std::string path = std::string(PROJECT_SOURCE_DIR) + "/Images/original1.jpg";
    const cv::Mat image = deepfake::utils::ImageLoader::loadBGR(path);
    if (image.empty()) {
        std::cerr << "ImageLoader::loadBGR returned empty image.\n";
        return 1;
    }
    if (image.type() != CV_8UC3) {
        std::cerr << "ImageLoader::loadBGR did not return CV_8UC3.\n";
        return 1;
    }

    const cv::Mat float_image = deepfake::utils::ImageLoader::toFloat01(image);
    if (float_image.empty()) {
        std::cerr << "ImageLoader::toFloat01 returned empty image.\n";
        return 1;
    }
    if (float_image.type() != CV_32FC3) {
        std::cerr << "ImageLoader::toFloat01 did not return CV_32FC3.\n";
        return 1;
    }
    return 0;
}
